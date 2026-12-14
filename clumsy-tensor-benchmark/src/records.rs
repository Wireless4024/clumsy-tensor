use anyhow::{
    Context,
    Result,
};
use clumsy_tensor_benchmark::{
    Backend,
    SCHEMA_VERSION,
    recipe_available,
};
use serde::Serialize;
use serde_json::{
    Value,
    json,
};
use sha2::{
    Digest,
    Sha256,
};
use std::{
    fs::File,
    io::{
        BufWriter,
        Read,
        Write,
    },
    path::Path,
};

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}
pub fn hash_bytes(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}
pub fn hash_file(path: &Path) -> Result<String> {
    let mut input = File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 65536];
    loop {
        let n = input.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    Ok(hex(&hash.finalize()))
}
pub fn create(path: &Path) -> Result<BufWriter<File>> {
    Ok(BufWriter::new(
        File::options()
            .write(true)
            .create_new(true)
            .open(path)
            .with_context(|| format!("create new result file {}", path.display()))?,
    ))
}
pub fn line(output: &mut impl Write, value: &impl Serialize) -> Result<()> {
    serde_json::to_writer(&mut *output, value)?;
    writeln!(output)?;
    Ok(())
}

/// Content-addressed backings in a new run directory; repeated recipes share bytes.
pub fn asset(root: &Path, bytes: &[u8]) -> Result<Value> {
    let sha256 = hash_bytes(bytes);
    let path = format!("assets/{sha256}.bin");
    std::fs::create_dir_all(root.join("assets"))?;
    match File::options().write(true).create_new(true).open(root.join(&path)) {
        Ok(mut file) => {
            file.write_all(bytes)?;
            file.flush()?;
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            anyhow::ensure!(
                hash_file(&root.join(&path))? == sha256,
                "existing asset differs: {path}"
            );
        }
        Err(error) => return Err(error.into()),
    }
    Ok(json!({"path":path,"sha256":sha256,"bytes":bytes.len()}))
}

/// Embedded declarations are inventory, not proof of a successful runtime launch.
pub fn inventory(root: &Path, backend: Backend) -> Result<usize> {
    let mut output = create(&root.join("inventory.jsonl"))?;
    let mut artifacts = create(&root.join("artifacts.jsonl"))?;
    let mut count = 0;
    let key = match backend {
        Backend::Cuda => clumsy_kernels::BackendKey::CUDA,
        Backend::Hip => clumsy_kernels::BackendKey::HIP,
    };
    for module in clumsy_kernels::MODULES {
        let (cubins, hsaco, symbols, ptx) =
            clumsy_kernels::catalogue::with_variant(module, key, |_, variant| match variant {
                Some(variant) => (variant.cubins(), variant.hsaco(), variant.symbols(), variant.ptx()),
                None => (&[][..], &[][..], &[][..], None),
            });
        let images: Vec<Value> = match backend {
            Backend::Cuda => cubins
                .iter()
                .map(|v| {
                    json!({"target":format!("sm_{}",v.sm),
                "sha256":hash_bytes(v.image),"bytes":v.image.len()})
                })
                .collect(),
            Backend::Hip => hsaco
                .iter()
                .map(|v| {
                    json!({"target":v.gfx,
                "sha256":hash_bytes(v.image),"bytes":v.image.len()})
                })
                .collect(),
        };
        line(
            &mut artifacts,
            &json!({"schema_version":SCHEMA_VERSION,"module":module.name(),"backend":backend,
            "exports":symbols.len(),"images":images,"ptx_sha256":if backend==Backend::Cuda {
                ptx.map(|text|hash_bytes(text.as_bytes()))} else {None}}),
        )?;
        for symbol in symbols {
            let recipe = recipe_available(module.name(), symbol.name);
            line(
                &mut output,
                &json!({"schema_version":SCHEMA_VERSION,"module":module.name(),
                "entrypoint":symbol.name,"backend":backend,"parameter_bytes":symbol.parameter_bytes,
                "parameter_align":symbol.parameter_align,
                "coverage":if recipe.is_some() {"recipe_ready"} else {"pending"},
                "recipe":recipe,
                "reason":if recipe.is_some() {None} else {Some("no executable recipe in this slice; includes deferred dtypes/backward/GEMM")},
                "measured":false}),
            )?;
            count += 1;
        }
    }
    output.flush()?;
    artifacts.flush()?;
    Ok(count)
}

#[cfg(feature = "cuda")]
fn cuda_identity(module: &str, source: clumsy_kernels::cuda::ModuleSource, image: &[u8]) -> Value {
    use clumsy_kernels::cuda::ModuleSource;
    let source = match source {
        ModuleSource::SuppliedCubin => "supplied_cubin",
        ModuleSource::SuppliedPtx => "supplied_ptx",
        ModuleSource::EmbeddedCubin => "embedded_cubin",
        ModuleSource::CachedCubin => "cached_cubin",
        ModuleSource::CompiledPtx => "compiled_ptx",
        ModuleSource::DriverPtx => "driver_ptx",
    };
    // Supplied PTX may have been assembled locally or handed to the driver.
    // The loader retains the actual cubin (ELF) or the JIT input, respectively.
    let scope = if image.starts_with(b"\x7fELF") {
        "executable_image"
    } else {
        "jit_input_only"
    };
    json!({"module":module,"source":source,"loaded_image_sha256":hash_bytes(image),"identity_scope":scope})
}

pub fn execution_identity(device: &clumsy_tensor::Device, selected: &[&clumsy_kernels::Module]) -> Result<Value> {
    #[cfg(feature = "cuda")]
    if let clumsy_tensor::Device::Cuda(device) = device {
        let gpu = device.gpu();
        let mut modules = Vec::new();
        for module in selected {
            modules.push(device.inspect_image(module, |source, image| cuda_identity(module.name(), source, image))?);
        }
        return Ok(
            json!({"backend":"cuda","ordinal":device.ordinal(),"name":device.context().name()?,
            "compute_capability":gpu.compute_capability,"compute_unit_count":gpu.compute_unit_count,"multiprocessor_count":gpu.multiprocessor_count,"l2_bytes":gpu.l2_bytes,
            "modules":modules}),
        );
    }
    #[cfg(feature = "hip")]
    if let clumsy_tensor::Device::Hip(device) = device {
        let gpu = device.gpu();
        let mut modules = Vec::new();
        for module in selected {
            modules.push(device.inspect_image(module, |image| {
                json!({"module":module.name(),
                "source":"loaded_hsaco","loaded_image_sha256":hash_bytes(image),"identity_scope":"executable_image"})
            })?);
        }
        let capabilities = device.context().capabilities();
        return Ok(
            json!({"backend":"hip","ordinal":device.ordinal(),"gfx":device.context().gfx_arch()?,
            "runtime_version":device.context().runtime_version()?,"compute_unit_count":gpu.compute_unit_count,"multiprocessor_count":gpu.multiprocessor_count,"l2_bytes":gpu.l2_bytes,
            "memory_pools":capabilities.memory_pools,"allocation":format!("{:?}",capabilities.allocation),"modules":modules}),
        );
    }
    let _ = (device, selected);
    // Other backends must supply their native artifact/device identity before
    // their results can be compared across runs; never pretend it is CUDA.
    Ok(json!({"identity_scope":"backend_identity_not_implemented"}))
}

pub fn execution_id(
    binary: &Value,
    backend: Backend,
    ordinal: usize,
    identity: &Value,
    environment: &Value,
) -> Result<String> {
    let mut identity = identity.clone();
    // Loading the same executable bytes from cache rather than fresh compilation
    // must not break an independent timing/correctness join. Retain source in run.json.
    if let Some(modules) = identity.get_mut("modules").and_then(Value::as_array_mut) {
        for module in modules {
            if let Some(module) = module.as_object_mut() {
                module.remove("source");
            }
        }
    }
    Ok(hash_bytes(&serde_json::to_vec(
        &json!({"binary":binary,"backend":backend,"ordinal":ordinal,
        "identity":identity,"environment":environment}),
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "cuda")]
    #[test]
    fn supplied_ptx_identity_describes_the_retained_bytes() {
        use clumsy_kernels::cuda::ModuleSource::SuppliedPtx;
        let compiled = cuda_identity("binary", SuppliedPtx, b"\x7fELF");
        let jit = cuda_identity("binary", SuppliedPtx, b".version 8.0\n\0");
        assert_eq!(compiled["source"], "supplied_ptx");
        assert_eq!(jit["source"], compiled["source"]);
        assert_eq!(compiled["identity_scope"], "executable_image");
        assert_eq!(jit["identity_scope"], "jit_input_only");
    }

    #[test]
    fn joins_follow_image_bytes_not_loader_cache_state() {
        let mut identity = json!({"modules":[{"module":"binary","source":"compiled_ptx",
            "loaded_image_sha256":"image-a","identity_scope":"executable_image"}]});
        let key = |identity: &Value| execution_id(&json!("binary"), Backend::Cuda, 0, identity, &json!({})).unwrap();
        let first = key(&identity);
        identity["modules"][0]["source"] = json!("cached_cubin");
        assert_eq!(first, key(&identity));
        identity["modules"][0]["loaded_image_sha256"] = json!("image-b");
        assert_ne!(first, key(&identity));
        identity["modules"]
            .as_array_mut()
            .unwrap()
            .push(json!({"module":"reduce","source":"supplied_cubin",
            "loaded_image_sha256":"reduce-a","identity_scope":"executable_image"}));
        let sum = key(&identity);
        identity["modules"][1]["loaded_image_sha256"] = json!("reduce-b");
        assert_ne!(sum, key(&identity));
    }
}
