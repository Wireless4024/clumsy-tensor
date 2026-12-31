use clumsy_rustflags::{
    Codegen,
    CodegenFlags,
    Gfx,
    Ptx,
    Sm,
    SmSuffix,
    TargetProfile,
    Wave,
    capabilities::{
        CudaCapability as C,
        PTX_LEVELS,
        TargetCapabilities,
    },
};

#[test]
fn identity_preserves_suffixes_and_non_numeric_gfx_names() {
    for (text, number, suffix, expected) in [
        ("89", 89, None, "sm_89"),
        ("sm_90a", 90, Some(SmSuffix::Architecture), "sm_90a"),
        ("120f", 120, Some(SmSuffix::Family), "sm_120f"),
    ] {
        let sm: Sm = text.parse().unwrap();
        assert_eq!(sm, Sm { number, suffix });
        assert_eq!(sm.to_string(), expected);
        assert_eq!(TargetProfile::cuda(sm, Ptx(88)).slug().to_string(), expected);
    }
    for invalid in ["", "native", "89aa", "9x", "-1", "sm_"] {
        assert!(invalid.parse::<Sm>().is_err());
    }
    for text in ["8.8", "ptx88", "88"] {
        assert_eq!(text.parse::<Ptx>(), Ok(Ptx(88)));
    }
    for invalid in ["", "8", "8.88", "+88", "8.x"] {
        assert!(invalid.parse::<Ptx>().is_err());
    }
    for text in ["gfx90a", "gfx1201", "gfx9999"] {
        let gfx = Gfx::parse(text).unwrap();
        assert_eq!(TargetProfile::hip(gfx, Some(Wave::Wave64)).slug().to_string(), text);
    }
}

#[test]
fn every_accepted_ptx_identity_can_be_parsed_after_display() {
    for text in ["0.0", "00", "ptx00", "0.8", "08", "ptx08", "8.8", "88", "ptx88"] {
        let ptx: Ptx = text.parse().unwrap();
        assert_eq!(ptx.to_string().parse::<Ptx>(), Ok(ptx), "{text}");
    }
    assert_eq!(Ptx(8).to_string(), "ptx08");
}

#[test]
fn parsed_profiles_use_the_final_options_without_defaulting_a_target() {
    let encoded = "-Ctarget-cpu=sm_80\x1f--codegen=target_cpu=sm_120f\x1f-Ctarget-feature=+ptx88,+ptx84\x1f-Ctarget-feature=-ptx88";
    let profile = TargetProfile::from_rustflags("nvptx64", encoded, "", false);
    assert_eq!(
        profile.sm(),
        Some(Sm {
            number: 120,
            suffix: Some(SmSuffix::Family)
        })
    );
    assert_eq!(profile.ptx(), Some(Ptx(84)));
    assert_eq!(profile.wave(), Some(Wave::Wave32));
    assert!(!profile.capabilities().cuda(C::Fp4Conversion));
    let missing = TargetProfile::from_rustflags("nvptx64", "", "", false);
    assert_eq!(missing.sm(), None);
    assert_eq!(missing.ptx(), None);
    for flags in [
        "",
        "-Ctarget-feature=+wavefrontsize32,+wavefrontsize64",
        "-Ctarget-feature=-wavefrontsize32,-wavefrontsize64",
    ] {
        assert_eq!(TargetProfile::from_rustflags("amdgpu", flags, "", false).wave(), None);
    }
    let host = TargetProfile::from_rustflags("wasm32", "", "", true);
    assert!(host.is_spirv());
    assert_eq!(host.slug().to_string(), "spirv");
}

#[test]
fn capabilities_keep_the_existing_target_and_override_rules() {
    for (arch, cpu, cfg, features) in [
        ("x86_64", "native", "f16c", ""),
        ("x86_64", "native", "avx512fp16", ""),
        ("aarch64", "generic", "fp16", ""),
        ("riscv64", "generic", "zfh", ""),
        ("nvptx64", "sm_89", "sm_70,sm_75,sm_80,sm_89", "+ptx88"),
        ("nvptx64", "sm_89", "sm_70,sm_80,sm_89", "+ptx80"),
        ("nvptx64", "sm_120a", "sm_100a,sm_120a", "+ptx88"),
        ("nvptx64", "sm_103a", "", "+ptx88"),
        ("amdgpu", "gfx1201", "", "+wavefrontsize32,-wavefrontsize64"),
        ("amdgpu", "gfx1201", "", "+wavefrontsize32,-fp8-conversion-insts"),
        ("amdgpu", "gfx1100", "", "+wavefrontsize32,-wavefrontsize64"),
        ("amdgpu", "gfx90a", "", "+wavefrontsize64,-wavefrontsize32"),
        ("amdgpu", "gfx942", "", "+wavefrontsize64,-mai-insts"),
        ("amdgpu", "gfx9999", "", "+wavefrontsize32,+16-bit-insts"),
        ("unknown", "gfx1201", "sm_70", "+wavefrontsize32"),
    ] {
        let flags = format!("-Ctarget-cpu={cpu}\x1f-Ctarget-feature={features}");
        let old = TargetCapabilities::new(arch, CodegenFlags::from_encoded(&flags), cfg);
        let new = TargetProfile::from_rustflags(arch, &flags, cfg, false).capabilities();
        assert_eq!(new.amdgpu(), old.amdgpu(), "{cpu}");
        assert_eq!(new.half_arithmetic(), old.half_arithmetic(), "{cpu}");
        for capability in [
            C::HalfArithmetic,
            C::Dp4a,
            C::LdMatrix,
            C::TanhApprox,
            C::AsyncCopy,
            C::AsyncCopyL2Prefetch,
            C::ReduxSync,
            C::Tf32RnaConversion,
            C::MmaM16N8K16F16F32,
            C::MmaM16N8K16F16F16,
            C::MmaM16N8K16Bf16F32,
            C::MmaM16N8K16I8,
            C::MmaM16N8K32I8,
            C::MmaM16N8K8Tf32,
            C::OcpFp8Conversion,
            C::MmaM16N8K32Fp8F32,
            C::MmaM16N8K32Fp8F16,
            C::Fp4Conversion,
            C::E8m0Conversion,
        ] {
            assert_eq!(new.cuda(capability), old.cuda(capability), "{cpu} {capability:?}");
        }
    }
}

#[test]
fn emitted_cfg_set_matches_the_existing_ptx_rule_for_every_level() {
    let registration = format!(
        "cargo::rustc-check-cfg=cfg(clumsy_spirv)\ncargo::rustc-check-cfg=cfg(clumsy_min_ptx, values({}))\n",
        PTX_LEVELS.map(|n| format!("\"{n}\"")).collect::<Vec<_>>().join(", ")
    );
    for arch in ["x86_64", "aarch64", "riscv64", "wasm32", "nvptx64", "amdgpu", "unknown"] {
        for level in 0..=151 {
            let flags = format!("-Ctarget-cpu=sm_89\x1f-Ctarget-feature=+ptx{level}");
            let profile = TargetProfile::from_rustflags(arch, &flags, "", false);
            let mut expected = registration.clone();
            if arch == "nvptx64" {
                for minimum in 70..=level.min(150) {
                    expected.push_str(&format!("cargo::rustc-cfg=clumsy_min_ptx=\"{minimum}\"\n"));
                }
            }
            let legacy = profile
                .emit_cfgs()
                .to_string()
                .lines()
                .filter(|line| line.contains("clumsy_min_ptx") || line.contains("clumsy_spirv"))
                .map(|line| format!("{line}\n"))
                .collect::<String>();
            assert_eq!(legacy, expected, "{arch} {level}");
        }
    }
}

#[test]
fn emitted_instruction_gates_preserve_cfg_membership_and_ptx_boundaries() {
    for arch in ["nvptx64", "amdgpu", "unknown"] {
        for features in [
            "",
            "sm_70",
            "sm_75",
            "sm_80",
            "sm_89",
            "sm_70,sm_80,sm_89",
            "sm_70,sm_75,sm_80,sm_89",
            "sm_100a",
            "sm_101a",
            "sm_120a",
            "sm_103a",
            "sm_120f",
            "sm_120a_extra",
        ] {
            for level in [None, Some(80), Some(81), Some(88)] {
                let flags = level.map_or_else(String::new, |n| format!("-Ctarget-feature=+ptx{n}"));
                let emitted = TargetProfile::from_rustflags(arch, &flags, features, false)
                    .emit_cfgs()
                    .to_string();
                let has = |feature| features.split(',').any(|value| value == feature);
                let cuda = arch == "nvptx64";
                let blackwell = has("sm_100a") || has("sm_101a") || has("sm_120a");
                for (name, expected) in [
                    ("half_arithmetic", cuda && has("sm_70")),
                    ("dp4a", cuda && has("sm_70")),
                    ("tanh_approx", cuda && has("sm_75")),
                    ("redux_sync", cuda && has("sm_80")),
                    (
                        "ocp_fp8_conversion",
                        cuda && has("sm_89") && level.is_some_and(|n| n >= 81),
                    ),
                    ("fp4_conversion", cuda && blackwell),
                    ("e8m0_conversion", cuda && blackwell),
                ] {
                    assert_eq!(
                        emitted
                            .lines()
                            .any(|line| line == format!("cargo::rustc-cfg=clumsy_cuda_cap={name:?}")),
                        expected,
                        "{arch}/{features}/{level:?}: {name}"
                    );
                }
                // The paired FP8 override is a declaration gate, not a PTX-qualified instruction.
                assert_eq!(
                    emitted.lines().any(|line| line == "cargo::rustc-cfg=clumsy_nvvm_sm89"),
                    has("sm_89")
                );
            }
        }
    }
}

#[test]
fn emitted_cross_backend_capabilities_keep_portable_targets_portable() {
    for (arch, cpu, features, overrides, half, fp8) in [
        ("x86_64", "native", "avx512fp16", "", true, false),
        ("x86_64", "native", "f16c", "", false, false),
        ("aarch64", "generic", "fp16", "", true, false),
        ("riscv64", "generic", "zfh", "", true, false),
        ("riscv64", "generic", "zfhmin", "", false, false),
        ("nvptx64", "sm_89", "sm_70,sm_89", "+ptx81", true, true),
        ("nvptx64", "sm_103a", "", "+ptx88", false, false),
        ("amdgpu", "gfx1201", "", "+wavefrontsize32", true, true),
        ("amdgpu", "gfx1201", "", "+wavefrontsize64", true, true),
        (
            "amdgpu",
            "gfx1201",
            "",
            "+wavefrontsize32,-16-bit-insts,-fp8-conversion-insts",
            false,
            false,
        ),
        ("amdgpu", "gfx942", "", "+wavefrontsize64", true, false),
        (
            "amdgpu",
            "gfx9999",
            "",
            "+16-bit-insts,+fp8-conversion-insts",
            false,
            false,
        ),
        (
            "unknown",
            "sm_89",
            "sm_70,sm_89,fp16,avx512fp16,zfh",
            "+ptx88",
            false,
            false,
        ),
    ] {
        let flags = format!("-Ctarget-cpu={cpu}\x1f-Ctarget-feature={overrides}");
        let emitted = TargetProfile::from_rustflags(arch, &flags, features, false)
            .emit_cfgs()
            .to_string();
        for (name, expected) in [
            ("clumsy_half_arithmetic", half),
            ("clumsy_ocp_fp8_conversion", fp8),
            (
                "clumsy_gfx12_wave32_wmma",
                cpu == "gfx1201" && overrides.starts_with("+wavefrontsize32"),
            ),
        ] {
            assert_eq!(
                emitted.lines().any(|line| line == format!("cargo::rustc-cfg={name}")),
                expected,
                "{arch}/{cpu}: {name}"
            );
        }
    }
}

#[test]
fn named_execution_predicates_keep_host_device_and_packet_widths_distinct() {
    for arch in ["x86_64", "aarch64", "wasm32", "nvptx64", "amdgpu", "unknown"] {
        for spirv in [false, true] {
            let target = TargetProfile::from_rustflags(arch, "", "", spirv);
            let cuda = arch == "nvptx64";
            let hip = arch == "amdgpu";
            assert_eq!(target.is_host(), !(cuda || hip || spirv));
            assert_eq!(target.is_device(), cuda || hip || spirv);
            assert_eq!(target.wide_packets(), !(cuda || hip));
            let emitted = target.emit_cfgs().to_string();
            for (name, expected) in [
                ("clumsy_cuda", cuda),
                ("clumsy_hip", hip),
                ("clumsy_host", !(cuda || hip || spirv)),
                ("clumsy_device", cuda || hip || spirv),
                ("clumsy_wide_packets", !(cuda || hip)),
            ] {
                assert_eq!(
                    emitted.lines().any(|line| line == format!("cargo::rustc-cfg={name}")),
                    expected,
                    "{arch} spirv={spirv}: {name}"
                );
            }
        }
    }
}

#[test]
fn serialization_keeps_codegen_policy_and_effective_feature_overrides() {
    let target = TargetProfile::cuda("sm_89".parse().unwrap(), Ptx(88));
    for installed_core in [false, true] {
        let encoded = target
            .rustflags(&Codegen::Cuda {
                panic: if installed_core { "abort" } else { "immediate-abort" },
                debug_assertions: false,
                debuginfo: Some("0"),
                strip: Some("debuginfo"),
                installed_core,
                ptx_features: None,
            })
            .to_string();
        let flags = CodegenFlags::from_encoded(&encoded);
        assert_eq!(flags.nvptx_cpu(), Ok("sm_89"));
        assert_eq!(flags.ptx_level(), Some(88));
        assert_eq!(
            flags.option("unsafe-allow-abi-mismatch"),
            installed_core.then_some(Some("target-cpu"))
        );
        assert_eq!(
            flags.option("panic"),
            Some(Some(if installed_core { "abort" } else { "immediate-abort" }))
        );
        assert_eq!(flags.option("debug-assertions"), Some(Some("off")));
    }
    let hip = TargetProfile::from_rustflags(
        "amdgpu",
        "-Ctarget-cpu=gfx1201\x1f-Ctarget-feature=+wavefrontsize32,-wavefrontsize64,-fp8-conversion-insts",
        "",
        false,
    );
    let encoded = hip
        .rustflags(&Codegen::Hip {
            opt_level: 3,
            panic: "immediate-abort",
            debug_assertions: false,
            line_info: true,
        })
        .to_string();
    let roundtrip = TargetProfile::from_rustflags("amdgpu", &encoded, "", false);
    assert_eq!(roundtrip.wave(), hip.wave());
    assert_eq!(roundtrip.capabilities().amdgpu(), hip.capabilities().amdgpu());
    assert!(encoded.contains("--cfg=clumsy_amdgpu_wave=\"32\""));
    assert!(encoded.contains("-Clink-arg=-plugin-opt=-mattr=+wavefrontsize32,-wavefrontsize64"));
    let lower = TargetProfile::cuda("sm_89".parse().unwrap(), Ptx(86));
    let override_flags = lower
        .rustflags(&Codegen::Cuda {
            panic: "abort",
            debug_assertions: false,
            debuginfo: None,
            strip: None,
            installed_core: true,
            ptx_features: Some("-ptx87,-ptx88,+ptx86"),
        })
        .to_string();
    let inherited = format!("-Ctarget-feature=+ptx88\x1f{override_flags}");
    assert_eq!(CodegenFlags::from_encoded(&inherited).ptx_level(), Some(86));
    assert_eq!(CodegenFlags::from_encoded(&override_flags).option("debuginfo"), None);
}

#[test]
fn device_assertions_change_only_the_requested_check_policy() {
    let cuda = TargetProfile::cuda("sm_89".parse().unwrap(), Ptx(88));
    let hip = TargetProfile::hip(Gfx::parse("gfx1201").unwrap(), Some(Wave::Wave32));
    for installed_core in [false, true] {
        let flags = |debug_assertions| {
            cuda.rustflags(&Codegen::Cuda {
                panic: "abort",
                debug_assertions,
                debuginfo: Some("line-directives-only"),
                strip: None,
                installed_core,
                ptx_features: None,
            })
            .to_string()
        };
        assert_eq!(
            flags(true),
            flags(false).replace("debug-assertions=off", "debug-assertions=on")
        );
        assert_eq!(
            CodegenFlags::from_encoded(&flags(true)).option("debug-assertions"),
            Some(Some("on"))
        );
    }
    let flags = |debug_assertions| {
        hip.rustflags(&Codegen::Hip {
            opt_level: 3,
            panic: "immediate-abort",
            debug_assertions,
            line_info: true,
        })
        .to_string()
    };
    assert_eq!(
        flags(true),
        flags(false).replace("debug-assertions=off", "debug-assertions=on")
    );
    assert_eq!(
        CodegenFlags::from_encoded(&flags(true)).option("debug-assertions"),
        Some(Some("on"))
    );
}
