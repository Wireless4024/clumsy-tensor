fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    clumsy_kernels_artifact::emit_package_features();
    println!("cargo::rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let flags = std::env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
    let features = std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let spirv = std::env::var_os("CARGO_CFG_CLUMSY_SPIRV").is_some();
    print!(
        "{}",
        clumsy_rustflags::TargetProfile::from_rustflags(&arch, &flags, &features, spirv).emit_cfgs()
    );
}
