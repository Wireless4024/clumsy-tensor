use clumsy_rustflags::{
    CodegenFlags,
    MissingNvptxCpu,
};

/// Cargo joins the flags with this separator in `CARGO_ENCODED_RUSTFLAGS`.
fn encoded(flags: &[&str]) -> String {
    flags.join("\x1f")
}

#[test]
fn every_rustc_spelling_names_the_same_option() {
    for flags in [
        encoded(&["-Ctarget-cpu=gfx1201"]),
        encoded(&["-C", "target-cpu=gfx1201"]),
        encoded(&["--codegen=target-cpu=gfx1201"]),
        encoded(&["--codegen", "target-cpu=gfx1201"]),
        encoded(&["-Ctarget_cpu=gfx1201"]),
        encoded(&[
            "-Z",
            "unstable-options",
            "--cfg",
            "target-cpu=gfx1036",
            "-C",
            "target_cpu=gfx1201",
        ]),
    ] {
        let flags = CodegenFlags::from_encoded(&flags);
        assert_eq!(flags.option("target-cpu"), Some(Some("gfx1201")), "{flags:?}");
        assert_eq!(flags.option("target_cpu"), Some(Some("gfx1201")), "{flags:?}");
        assert_eq!(flags.target_cpu(), Some("gfx1201"), "{flags:?}");
        assert_eq!(flags.amdgpu_cpu(), Some("1201"), "{flags:?}");
    }
    assert_eq!(CodegenFlags::from_encoded("").option("target-cpu"), None);
    assert_eq!(CodegenFlags::from_encoded("-C").option("target-cpu"), None);
    assert_eq!(
        CodegenFlags::from_encoded("-Clinker-plugin-lto").option("linker-plugin-lto"),
        Some(None)
    );
    // A link argument that looks like a codegen option stays a link argument.
    let nested = encoded(&["-Clink-arg=-Ctarget-cpu=gfx1036"]);
    assert_eq!(CodegenFlags::from_encoded(&nested).target_cpu(), None);
}

#[test]
fn a_repeated_option_takes_its_last_value() {
    // A per-target environment list is appended to the configured one.
    let flags = encoded(&["-C", "target-cpu=gfx1036", "-Ctarget-cpu=gfx1201"]);
    assert_eq!(CodegenFlags::from_encoded(&flags).amdgpu_cpu(), Some("1201"));
    let flags = encoded(&["-Ctarget-cpu=gfx1201", "-Ctarget-cpu=native"]);
    assert_eq!(CodegenFlags::from_encoded(&flags).amdgpu_cpu(), None);

    let wave = |flags: &[&str]| CodegenFlags::from_encoded(&encoded(flags)).amdgpu_wave64();
    assert_eq!(wave(&["-Ctarget-cpu=gfx1201"]), None);
    assert_eq!(
        wave(&["-Ctarget-feature=-wavefrontsize32,+wavefrontsize64"]),
        Some(true)
    );
    // A later enable does not turn the other width off: both stay on, and
    // that names no single wave size.
    assert_eq!(
        wave(&[
            "-C",
            "target-feature=+wavefrontsize64",
            "--codegen=target_feature=+wavefrontsize32"
        ]),
        None
    );
    assert_eq!(
        wave(&[
            "-C",
            "target-feature=+wavefrontsize64",
            "--codegen=target_feature=+wavefrontsize32,-wavefrontsize64"
        ]),
        Some(false)
    );
    assert_eq!(
        wave(&["-Ctarget-feature=+wavefrontsize32", "-Ctarget-feature=-wavefrontsize32"]),
        None
    );
}

#[test]
fn linker_plugin_lto_is_off_only_for_a_negative_last_value() {
    let lto = |flags: &[&str]| CodegenFlags::from_encoded(&encoded(flags)).linker_plugin_lto();
    assert!(lto(&["-Clinker-plugin-lto"]));
    assert!(lto(&["-C", "linker-plugin-lto"]));
    for enabled in ["y", "yes", "on", "true", "/opt/llvm/lib/LLVMgold.so"] {
        assert!(lto(&[&format!("-Clinker-plugin-lto={enabled}")]), "{enabled}");
        assert!(
            lto(&["--codegen", &format!("linker_plugin_lto={enabled}")]),
            "{enabled}"
        );
    }
    for disabled in ["n", "no", "off", "false"] {
        assert!(!lto(&[&format!("-Clinker-plugin-lto={disabled}")]), "{disabled}");
        assert!(
            !lto(&["-Clinker-plugin-lto", &format!("-Clinker-plugin-lto={disabled}")]),
            "{disabled}"
        );
        assert!(
            lto(&[&format!("-Clinker-plugin-lto={disabled}"), "-Clinker-plugin-lto"]),
            "{disabled}"
        );
    }
    assert!(!lto(&[]));
    assert!(!lto(&["-Ctarget-cpu=gfx1201"]));
}

#[test]
fn target_features_apply_in_flag_order() {
    let flags = encoded(&[
        "-Ctarget-feature=-16-bit-insts,+16-bit-insts",
        "-C",
        "target_feature=-fp8-conversion-insts",
    ]);
    let flags = CodegenFlags::from_encoded(&flags);
    assert_eq!(flags.target_feature("16-bit-insts"), Some(true));
    assert_eq!(flags.target_feature("fp8-conversion-insts"), Some(false));
    assert_eq!(flags.target_feature("wavefrontsize32"), None);
    assert_eq!(
        flags.target_features().collect::<Vec<_>>(),
        [
            ("16-bit-insts", false),
            ("16-bit-insts", true),
            ("fp8-conversion-insts", false)
        ]
    );
}

#[test]
fn nvptx_requires_an_explicit_sm_processor() {
    let flags = encoded(&["-C", "target-cpu=sm_89"]);
    assert_eq!(CodegenFlags::from_encoded(&flags).nvptx_cpu(), Ok("sm_89"));
    let flags = encoded(&["-Ctarget-cpu=sm_80", "-Ctarget-cpu=sm_120a"]);
    assert_eq!(CodegenFlags::from_encoded(&flags).nvptx_cpu(), Ok("sm_120a"));
    // An empty or unrelated override is what replaces a configured target block.
    for flags in [
        String::new(),
        encoded(&["-Dwarnings"]),
        encoded(&["-C", "opt-level=3"]),
        encoded(&["-Ctarget-cpu=native"]),
    ] {
        let error = CodegenFlags::from_encoded(&flags).nvptx_cpu().unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("target-cpu=sm_")
                && message.contains("CARGO_ENCODED_RUSTFLAGS")
                && message.contains("CARGO_BUILD_RUSTFLAGS")
                && message.contains("print-config --sm <SM> --ptx <PTX>"),
            "{flags:?}: {message}"
        );
    }
    assert_eq!(
        CodegenFlags::from_encoded("-Ctarget-cpu=native").nvptx_cpu(),
        Err(MissingNvptxCpu { found: Some("native") })
    );
    assert_eq!(
        CodegenFlags::from_encoded("").nvptx_cpu(),
        Err(MissingNvptxCpu { found: None })
    );
}

#[test]
fn the_ptx_level_is_the_highest_one_left_enabled() {
    let ptx = |flags: &[&str]| CodegenFlags::from_encoded(&encoded(flags)).ptx_level();
    assert_eq!(ptx(&["-C", "target-feature=+ptx88"]), Some(88));
    assert_eq!(
        ptx(&["-Ctarget-feature=+ptx74", "--codegen=target_feature=+ptx88"]),
        Some(88)
    );
    assert_eq!(ptx(&["-Ctarget-feature=+ptx88,+ptx70"]), Some(88));
    assert_eq!(ptx(&["-Ctarget-cpu=sm_89"]), None);
    assert_eq!(ptx(&["-Ctarget-feature=+ptx88", "-C", "target-feature=-ptx88"]), None);
    // A disable removes its own level only.
    let lowered = |later: &str| ptx(&["-Ctarget-feature=+ptx88", later]);
    assert_eq!(lowered("-Ctarget-feature=-ptx88,+ptx86"), Some(86));
    assert_eq!(lowered("-Ctarget-feature=+ptx86,-ptx87,-ptx88"), Some(86));
    assert_eq!(lowered("-Ctarget-feature=-ptx87,+ptx86"), Some(88));
    assert_eq!(lowered("-Ctarget-feature=-ptx90,-ptx91,+ptx88"), Some(88));
}
