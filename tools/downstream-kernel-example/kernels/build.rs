fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    clumsy_kernels_artifact::emit_package_features();
}
