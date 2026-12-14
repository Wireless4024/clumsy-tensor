fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(feature = "cuda")]
    {
        use clumsy_kernels_artifact::ModuleBuilder;
        println!("cargo::rerun-if-env-changed=GGML_BENCH_PTX");
        let mut module = ModuleBuilder::new("ggml_bench")?;
        if let Some(path) = std::env::var_os("GGML_BENCH_PTX") {
            module.ptx(path)?;
        }
        module.finish()?;
    }
    Ok(())
}
