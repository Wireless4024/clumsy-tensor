fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    #[allow(unused_mut)]
    let mut module = clumsy_kernels_artifact::ModuleBuilder::new("external")?;
    #[cfg(feature = "cuda")]
    {
        module.cargo_ptx("independent-kernel")?;
        let mut explicit = clumsy_kernels_artifact::ModuleBuilder::new("explicit")?;
        explicit.ptx("kernels/write_value.ptx")?;
        explicit.finish()?;
    }
    #[cfg(feature = "hip")]
    module.hsa_from_env("EXTERNAL_HSA", "artifacts")?;
    module.finish()?;
    Ok(())
}
