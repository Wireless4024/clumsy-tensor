use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_kernels::{
    BackendKey,
    catalogue::{
        with_module,
        with_variant,
    },
};
use downstream_kernel_example::PtxSource;

fn main() -> Result<()> {
    ensure!(with_module("nn", |_, _| ()).is_some(), "missing built-in nn");
    let (id, source) = with_module("write_value", |id, module| {
        with_variant(module, BackendKey::CUDA, |_, variant| {
            let ptx = variant
                .and_then(|variant| variant.get_artifact::<PtxSource>())
                .context("missing CUDA PTX source")?;
            ensure!(ptx.0.contains(".entry write_value("), "wrong downstream artifact");
            Ok::<_, anyhow::Error>((id, core::ptr::from_ref(ptx)))
        })
    })
    .context("write_value factory was not linked")??;
    ensure!(
        id.with(|module| with_variant(module, BackendKey::CUDA, |_, variant| {
            variant.and_then(|variant| variant.get_artifact::<PtxSource>().map(core::ptr::from_ref))
        })) == Some(source),
        "ID did not resolve to the same stored artifact"
    );
    println!("CATALOGUE_PASS built_in=nn downstream=write_value lookup=name,id");
    #[cfg(feature = "cuda")]
    {
        use clumsy_kernels::{
            Modules,
            cuda::CudaContext,
        };
        let modules = Modules::new(CudaContext::new(0)?)?;
        let source = id
            .with(|module| modules.source(module))
            .context("write_value was not eagerly loaded")?;
        println!("CATALOGUE_CUDA_PASS module=write_value source={source:?}");
    }
    Ok(())
}
