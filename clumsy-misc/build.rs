//! Package this extension's images. Compilation is a separate author-side step.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    #[allow(unused_mut)]
    let mut module = clumsy_kernels_artifact::ModuleBuilder::new("misc")?;
    #[cfg(feature = "cuda")]
    module.cargo_ptx("clumsy-misc-kernels")?;
    #[cfg(feature = "hip")]
    module.hsa_from_env("CLUMSY_AMDGPU_MISC", "artifacts")?;
    module.finish()?;
    Ok(())
}
