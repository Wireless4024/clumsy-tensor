//! Load selected native API tables without initializing a GPU or creating handles.
//! For example: `--features hip,vendor-header --example probe_native_libraries -- hip`.
use std::error::Error;

fn probe(component: &str) -> Result<(), Box<dyn Error>> {
    match component {
        #[cfg(feature = "cuda")]
        "cuda" => clumsy_gpu_driver::sys::cuda::api().map(|_| ()).map_err(Into::into),
        #[cfg(feature = "hip")]
        "hip" => clumsy_gpu_driver::sys::hip::api().map(|_| ()).map_err(Into::into),
        #[cfg(feature = "cublaslt")]
        "cublaslt" => clumsy_gpu_driver::sys::cublaslt::api().map(|_| ()).map_err(Into::into),
        #[cfg(feature = "hipblaslt")]
        "hipblaslt" => clumsy_gpu_driver::sys::hipblaslt::api().map(|_| ()).map_err(Into::into),
        _ => Err(format!(
            "unknown or disabled component: {component}; select cuda, hip, cublaslt or hipblaslt and enable its feature"
        )
        .into()),
    }
}
fn main() -> Result<(), Box<dyn Error>> {
    let components: Vec<_> = std::env::args().skip(1).collect();
    if components.is_empty() {
        return Err("select one or more native libraries: cuda, hip, cublaslt, hipblaslt".into());
    }
    for component in components {
        probe(&component)?;
        // cuBLASLt has no checked-in declarations, whatever the other components use.
        let bindings = if component == "cublaslt" {
            "SDK header"
        } else {
            clumsy_gpu_driver::sys::BINDING_SOURCE
        };
        println!("NATIVE_LIBRARY_OK {component} bindings={bindings}");
    }
    Ok(())
}
