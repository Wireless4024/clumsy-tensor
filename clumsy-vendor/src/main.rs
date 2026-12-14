fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let backend = args.next().unwrap_or_default();
    anyhow::ensure!(
        matches!(backend.as_str(), "cuda" | "rocm"),
        "usage: cargo run -p clumsy-vendor -- <cuda|rocm> [cublaslt|nvtx|hipblaslt|roctx ...]; configuration uses CLUMSY_VENDOR_* and CLUMSY_CUDA/ROCM_VERSION"
    );
    let mut components = vec![if backend == "cuda" { "cuda" } else { "hip" }.into()];
    components.extend(args);
    let executable = std::env::current_exe()?;
    let target = executable
        .parent()
        .and_then(std::path::Path::parent)
        .ok_or_else(|| anyhow::anyhow!("cannot locate prefetch output directory; set CLUMSY_VENDOR_CACHE"))?;
    let options = clumsy_vendor::Options::from_env(target.join("clumsy-vendor"))?;
    let request = clumsy_vendor::Request {
        backend,
        target: "x86_64-unknown-linux-gnu".into(),
        components,
    };
    let resolved = clumsy_vendor::resolve(&request, &options)?;
    println!(
        "{} {}\nroot={}\nidentity={}\nreceipt={}",
        resolved.backend,
        resolved.release,
        resolved.root.display(),
        resolved.identity,
        resolved.receipt.display()
    );
    println!(
        "Reuse bundles/{}/manifest.json with CLUMSY_VENDOR_MANIFEST. Keep artifacts/ and bundles/ together when relocating with CLUMSY_VENDOR_ROOT.",
        resolved.identity
    );
    Ok(())
}
