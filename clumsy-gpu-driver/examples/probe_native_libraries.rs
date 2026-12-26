//! Load selected native API tables without initializing a GPU or creating handles.
//! For example: `--features hip,vendor-header --example probe_native_libraries -- hip`.
//! `--features cuda,hip --example probe_native_libraries -- --blaslt-candidates cublaslt`
//! lists local runtime candidates before deciding whether to build the optional bindings.
#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_gpu_driver::environment;
use std::error::Error;

#[cfg(any(feature = "cuda", feature = "hip"))]
#[path = "../src/sys/search.rs"]
mod search;

#[cfg(any(feature = "cuda", feature = "hip"))]
fn blaslt_candidates(component: &str) -> Result<(), Box<dyn Error>> {
    use std::io::Write;

    let library = match component {
        "cublaslt" => {
            if environment::find_header(&environment::CUDA, "cublasLt.h").is_err() {
                print!("MISSING_HEADER");
                return Ok(());
            }
            search::CUBLASLT
        }
        "hipblaslt" => search::HIPBLASLT,
        _ => return Err("select cublaslt or hipblaslt".into()),
    };
    // NUL separates paths even when an SDK directory contains whitespace.
    let mut out = std::io::stdout().lock();
    let mut emit = |path: std::ffi::OsString| {
        out.write_all(path.as_encoded_bytes())?;
        out.write_all(b"\0")
    };
    if let Some(path) = std::env::var_os(library.variable) {
        emit(path)?;
    } else {
        library.defaults().try_for_each(emit)?;
    }
    Ok(())
}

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
    #[cfg(any(feature = "cuda", feature = "hip"))]
    if let [option, component] = components.as_slice()
        && option == "--blaslt-candidates"
    {
        return blaslt_candidates(component);
    }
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
