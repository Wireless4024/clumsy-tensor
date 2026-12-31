//! Cargo builds and embeds the device artifacts; native annotations belong to the driver.
//! https://doc.rust-lang.org/cargo/reference/unstable.html#artifact-dependencies
#[cfg(any(feature = "cuda", feature = "hip", feature = "shaders"))]
use std::env;
include!("families.rs");
macro_rules! families {
    ($($variant:ident => $constant:ident($package:ident, $alias:ident, $name:literal)),+ $(,)?) => {
        #[cfg(any(feature = "cuda", feature = "hip", feature = "shaders"))]
        const FAMILIES: &[&str] = &[$($name),+];
    };
}
kernel_families!(families);
#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_kernels_artifact::Backend;
#[cfg(any(feature = "cuda", feature = "hip", feature = "shaders"))]
use clumsy_kernels_artifact::ImageStore;
#[cfg(any(feature = "cuda", feature = "hip", feature = "shaders"))]
use clumsy_kernels_artifact::ModuleBuilder;
#[cfg(any(feature = "cuda", feature = "hip", feature = "shaders"))]
use std::path::{
    Path,
    PathBuf,
};

#[cfg(feature = "cuda")]
use std::fs;

#[cfg(all(feature = "download-kernels", any(feature = "cuda", feature = "hip")))]
#[path = "build/download.rs"]
mod download;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=families.rs");
    println!("cargo::rustc-check-cfg=cfg(clumsy_hip_embedded)");
    #[cfg(any(feature = "cuda", feature = "hip", feature = "shaders"))]
    embed(&PathBuf::from(env::var_os("OUT_DIR").unwrap()));
}

// Embed each family's artifacts and derive a separate symbol table for each backend.
#[cfg(any(feature = "cuda", feature = "hip", feature = "shaders"))]
fn embed(out: &Path) {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    let store = image_store(out);
    #[cfg(any(feature = "cuda", feature = "hip"))]
    let archives = store
        .as_ref()
        .map(|store| store.archives().expect("native distribution archives"))
        .unwrap_or_default();
    #[cfg(feature = "shaders")]
    let shaders = shader_formats().map(|formats| (shader_store(), formats));
    #[cfg(feature = "hip")]
    let images = if cfg!(feature = "built-in") {
        store
            .as_ref()
            .map(|store| store.images().expect("native images"))
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    // The HIP catalogue is all or nothing. With no image for a family this build embeds,
    // from a store, an archive or a family file, the build embeds none and every family
    // takes its image at run time. Images of other modules decide nothing.
    #[cfg(feature = "hip")]
    let supplied = FAMILIES.iter().any(|&name| {
        archives
            .iter()
            .any(|archive| archive.module.as_ref() == name && archive.backend == Backend::Hip)
            || (hip_required(name)
                && (images
                    .iter()
                    .any(|image| image.module == name && image.backend == Backend::Hip)
                    || hip::overridden(name)))
    });
    #[cfg(feature = "cuda")]
    let portable = {
        println!("cargo::rerun-if-env-changed=CLUMSY_CUDA_PORTABLE");
        let enabled = env::var_os("CLUMSY_CUDA_PORTABLE").as_deref() == Some("1".as_ref());
        if enabled {
            println!("cargo::rustc-cfg=clumsy_portable_cuda");
            if let Some(store) = &store {
                assert!(
                    !store
                        .images()
                        .expect("kernel store")
                        .iter()
                        .any(|i| i.backend == Backend::Cuda),
                    "CLUMSY_CUDA_PORTABLE=1 refuses prebuilt CUDA cubins in {}",
                    store.directory().display()
                );
            }
        }
        println!("cargo::rustc-check-cfg=cfg(clumsy_portable_cuda)");
        enabled
    };
    #[cfg(feature = "cuda")]
    let sms = if portable || FAMILIES.iter().any(|name| carrier_ptx(name).is_some()) {
        bundle_sms()
    } else {
        Vec::new()
    };
    let base = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let base = base.as_path();
    #[cfg(feature = "cuda")]
    let sms = sms.as_slice();
    #[cfg(feature = "hip")]
    let images = images.as_slice();
    // Every file a family writes carries its name, so families are packaged
    // concurrently, on at most as many threads as Cargo allows jobs. Results keep the
    // catalogue order, which keeps the processor report stable.
    let processors: Vec<Option<(&str, Vec<String>)>> = bounded(FAMILIES, |&name| {
        let mut module = ModuleBuilder::at(name, base, out).expect("built-in module");
        #[cfg(feature = "cuda")]
        {
            let cubins = if let Some(archive) = archives
                .iter()
                .find(|archive| archive.module.as_ref() == name && archive.backend == Backend::Cuda)
            {
                if portable {
                    let manifest = archive.metadata().expect("CUDA archive receipt");
                    assert!(
                        manifest.portable_cuda(),
                        "CLUMSY_CUDA_PORTABLE=1 requires a PTX-only archive for {name}"
                    );
                    let mut targets: Vec<_> = manifest
                        .images
                        .iter()
                        .map(|i| match i.runtime_target().expect("CUDA archive target") {
                            clumsy_kernels_artifact::Target::Sm(n) => n,
                            _ => unreachable!(),
                        })
                        .collect();
                    targets.sort_unstable();
                    assert!(
                        sms.is_empty() || targets == sms,
                        "portable {name} archive targets {targets:?} do not match CLUMSY_BUNDLE_SMS {sms:?}"
                    );
                }
                module
                    .archive(&archive.path, &[])
                    .unwrap_or_else(|error| panic!("package CUDA {name}: {error}"));
                String::from("&[]\n")
            } else {
                cuda_images(name, sms, out, &mut module, portable)
            };
            fs::write(out.join(format!("{name}_cubins.rs")), cubins)
                .unwrap_or_else(|error| panic!("write {name} cubins: {error}"));
        }
        #[cfg(feature = "hip")]
        let processors = if let Some(archive) = archives
            .iter()
            .find(|archive| archive.module.as_ref() == name && archive.backend == Backend::Hip)
        {
            Some((name, hip::embed_archive(name, archive, &mut module)))
        } else {
            hip_required(name).then(|| (name, hip::embed(name, images, supplied, &mut module)))
        };
        #[cfg(not(feature = "hip"))]
        let processors = None;
        #[cfg(feature = "shaders")]
        if let Some((store, formats)) = &shaders {
            embed_shaders(name, store, *formats, &mut module);
        }
        // Empty image selections keep their logical slot without a dummy variant.
        module
            .finish()
            .unwrap_or_else(|error| panic!("package {name}: {error}"));
        processors
    });
    #[cfg(feature = "hip")]
    {
        let families: Vec<_> = processors.into_iter().flatten().collect();
        if !families.is_empty() && families.iter().all(|(_, embedded)| embedded.is_empty()) {
            println!(
                "cargo::warning=no AMD image was supplied to this build: no HIP image is embedded and every family loads its image at run time; run {} or set CLUMSY_KERNEL_BUNDLE to embed them",
                amd_rebuild("<gfx>")
            );
        }
        if families.iter().any(|(_, embedded)| !embedded.is_empty()) {
            println!("cargo::rustc-cfg=clumsy_hip_embedded");
        }
        warn_partial_processors(&families);
    }
    #[cfg(not(feature = "hip"))]
    drop(processors);
}

// Whether this build takes the family's HIP image from the image store or a family file.
#[cfg(feature = "hip")]
fn hip_required(name: &str) -> bool {
    cfg!(feature = "built-in") && (name != "ggml" || cfg!(feature = "ggml"))
}

// Cargo unifies explicit requests with the provider's optional defaults.
// Use the target, not the machine running this script: Apple supports Metal
// and MoltenVK, while a browser has no SPIR-V passthrough.
#[cfg(feature = "shaders")]
fn shader_formats() -> Option<clumsy_kernels_artifact::ShaderFormats> {
    use clumsy_kernels_artifact::ShaderFormats;
    let platform = cfg!(feature = "platform-shaders");
    let wasm = env::var("CARGO_CFG_TARGET_ARCH").is_ok_and(|arch| arch == "wasm32");
    let apple = env::var("CARGO_CFG_TARGET_VENDOR").is_ok_and(|vendor| vendor == "apple");
    let spirv = cfg!(feature = "spirv") || (platform && !wasm);
    let wgsl = cfg!(feature = "wgsl") || (platform && (wasm || apple));
    match (spirv, wgsl) {
        (true, true) => Some(ShaderFormats::Both),
        (true, false) => Some(ShaderFormats::Spirv),
        (false, true) => Some(ShaderFormats::Wgsl),
        (false, false) => None,
    }
}

// Shader archives come from the workspace store or the explicit bundle. Cargo
// reruns a script that watches a missing path on every build, and that
// recompiles this crate and everything above it, so only an existing store is
// watched. A workspace that has a `target` directory gets an empty store, so
// the archives `cargo xtask spirv` publishes later are still noticed.
#[cfg(feature = "shaders")]
fn shader_store() -> ImageStore {
    println!("cargo::rerun-if-env-changed=CLUMSY_KERNEL_BUNDLE");
    let explicit = env::var_os("CLUMSY_KERNEL_BUNDLE").map(PathBuf::from);
    let package = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let store = match &explicit {
        Some(directory) => ImageStore::new(directory),
        None => ImageStore::workspace(package.parent().expect("clumsy-kernels workspace"), false),
    };
    assert!(
        explicit.is_none() || store.directory().is_dir(),
        "CLUMSY_KERNEL_BUNDLE={} is not a directory",
        store.directory().display()
    );
    if explicit.is_none() && package.parent().is_some_and(|root| root.join("target").is_dir()) {
        // Best effort: without it the build embeds nothing, as with no store.
        let _ = std::fs::create_dir_all(store.directory());
    }
    if store.directory().is_dir() {
        println!("cargo::rerun-if-changed={}", store.directory().display());
    }
    store
}

// A family with no published archive gets no WGPU variant; loading it on
// that provider then names the command that publishes one.
#[cfg(feature = "shaders")]
fn embed_shaders(
    name: &str,
    store: &ImageStore,
    formats: clumsy_kernels_artifact::ShaderFormats,
    module: &mut ModuleBuilder,
) {
    let stored = store
        .shaders(name, clumsy_kernels_artifact::SHADER_PROFILE)
        .unwrap_or_else(|error| panic!("{name} shaders: {error}"));
    if !stored.receipt().is_file() {
        return;
    }
    module
        .shaders(&stored, formats)
        .unwrap_or_else(|error| panic!("{name} shaders: {error}"));
}

/// Runs `work` once per item on at most `NUM_JOBS` threads and returns the results in
/// item order. A panic in any item is raised again here.
#[cfg(any(feature = "cuda", feature = "hip", feature = "shaders"))]
fn bounded<T: Sync, R: Send>(items: &[T], work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    use std::sync::{
        Mutex,
        atomic::{
            AtomicUsize,
            Ordering,
        },
    };
    let jobs = std::env::var("NUM_JOBS")
        .ok()
        .and_then(|jobs| jobs.parse::<usize>().ok())
        .unwrap_or(1);
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<R>>> = items.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..jobs.clamp(1, items.len().max(1)))
            .map(|_| {
                scope.spawn(|| {
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(index) else { break };
                        *slots[index].lock().unwrap() = Some(work(item));
                    }
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        }
    });
    slots
        .into_iter()
        .map(|slot| slot.into_inner().unwrap().unwrap())
        .collect()
}

// A card loads every family from images built for its own processor. A slot
// can have several processors; report an incomplete per-processor catalogue
// before it fails at its first launch.
#[cfg(feature = "hip")]
fn warn_partial_processors(families: &[(&str, Vec<String>)]) {
    let mut all: Vec<&str> = families
        .iter()
        .flat_map(|(_, gfx)| gfx.iter().map(String::as_str))
        .collect();
    all.sort_unstable();
    all.dedup();
    for gfx in all {
        let missing: Vec<&str> = families
            .iter()
            .filter(|(_, embedded)| embedded.iter().all(|known| known != gfx))
            .map(|(name, _)| *name)
            .collect();
        if !missing.is_empty() {
            println!(
                "cargo::warning=AMD {gfx} has no embedded image for {}; run {}",
                missing.join(", "),
                amd_rebuild(gfx)
            );
        }
    }
}

/// The command that builds every AMD family image this build embeds.
#[cfg(feature = "hip")]
fn amd_rebuild(gfx: &str) -> String {
    format!(
        "cargo xtask amdgpu --gfx {gfx} --all-families{}{}",
        if cfg!(feature = "ggml") { " --ggml" } else { "" },
        if cfg!(feature = "vendor-math") {
            " --vendor-math"
        } else {
            ""
        }
    )
}

// Native archives embed without decoding. Development HIP images are read
// individually; development CUDA uses the current builtin PTX.
#[cfg(any(feature = "cuda", feature = "hip"))]
fn image_store(_out: &Path) -> Option<ImageStore> {
    println!("cargo::rerun-if-env-changed=CLUMSY_KERNEL_BUNDLE");
    let explicit = env::var_os("CLUMSY_KERNEL_BUNDLE").map(PathBuf::from);
    #[cfg(feature = "download-kernels")]
    if explicit.is_none() {
        return Some(download::store(_out).unwrap_or_else(|error| panic!("download-kernels: {error}")));
    }
    let package = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let store = explicit.as_ref().map(ImageStore::new).unwrap_or_else(|| {
        ImageStore::workspace(
            package.parent().expect("clumsy-kernels workspace"),
            cfg!(feature = "vendor-math"),
        )
    });
    if !store.directory().is_dir() {
        assert!(
            explicit.is_none(),
            "CLUMSY_KERNEL_BUNDLE={} is not a directory",
            store.directory().display()
        );
        // Cargo reruns a script that watches a missing path on every build, so only an
        // existing store is watched. A workspace that has a `target` directory gets an
        // empty store, so images published later are still noticed.
        if package.parent().is_some_and(|root| root.join("target").is_dir()) {
            let _ = std::fs::create_dir_all(store.directory());
        }
        if !store.directory().is_dir() {
            return None;
        }
    }
    println!("cargo::rerun-if-changed={}", store.directory().display());
    let images = store.images().expect("native images");
    for archive in store.archives().expect("native archives") {
        assert!(
            !images
                .iter()
                .any(|image| image.module == archive.module.as_ref() && image.backend == archive.backend),
            "mixed loose and archived images for {} ({})",
            archive.module,
            archive.backend.constant()
        );
    }
    Some(store)
}

// SM versions to assemble embedded cubins for under `bundle`, e.g. `CLUMSY_BUNDLE_SMS=89,90,120`.
#[cfg(feature = "cuda")]
fn bundle_sms() -> Vec<u32> {
    println!("cargo::rerun-if-env-changed=CLUMSY_BUNDLE_SMS");
    for name in ["PTXAS", "CUDA_HOME", "CUDA_PATH", "CUDA_ROOT", "CUDA_TOOLKIT_ROOT_DIR"] {
        println!("cargo::rerun-if-env-changed={name}");
    }
    if env::var_os("CARGO_FEATURE_BUNDLE").is_none() {
        return Vec::new();
    }
    let Some(list) = env::var_os("CLUMSY_BUNDLE_SMS") else {
        if env::var_os("CARGO_FEATURE_CUDA").is_some() {
            println!("cargo::warning=CLUMSY_BUNDLE_SMS is unset; no cubins bundled, CUDA will compile PTX at run time");
        }
        return Vec::new();
    };
    let list = list.to_str().expect("CLUMSY_BUNDLE_SMS is not UTF-8");
    let mut sms: Vec<u32> = list
        .split(',')
        .map(str::trim)
        .filter(|sm| !sm.is_empty())
        .map(|sm| {
            sm.strip_prefix("sm_")
                .unwrap_or(sm)
                .parse()
                .unwrap_or_else(|_| panic!("CLUMSY_BUNDLE_SMS entry {sm:?} is not an SM version like 89"))
        })
        .collect();
    sms.sort_unstable();
    sms.dedup();
    if sms.is_empty() && env::var_os("CARGO_FEATURE_CUDA").is_some() {
        println!("cargo::warning=CLUMSY_BUNDLE_SMS names no SM; no cubins bundled, CUDA will compile PTX at run time");
    }
    sms
}

// The PTX the carrier built for one family. A registry package has no carrier:
// it embeds only a bundle store's archives and otherwise loads images at run time.
#[cfg(feature = "cuda")]
fn carrier_ptx(name: &str) -> Option<&'static str> {
    #[cfg(feature = "cuda-carrier")]
    return clumsy_kernels_builtin::ptx(name);
    #[cfg(not(feature = "cuda-carrier"))]
    {
        let _ = name;
        None
    }
}

// Direct Cargo builds provide one PTX target. Portable packaging preserves that
// target; the ordinary bundler may also assemble cubins for the requested SMs.
#[cfg(feature = "cuda")]
fn cuda_images(name: &str, sms: &[u32], out: &Path, module: &mut ModuleBuilder, portable: bool) -> String {
    let Some(text) = carrier_ptx(name) else {
        return String::from("&[]\n");
    };
    let ptx = clumsy_kernels_artifact::PtxModule::parse(text).unwrap_or_else(|error| panic!("{name} PTX: {error}"));
    if portable && !sms.is_empty() {
        let [sm] = sms else {
            panic!(
                "multiple portable CUDA targets require per-SM archives: build with CLUMSY_CUDA_PORTABLE=1 cargo xtask cuda --distribution --sm <list> and set CLUMSY_KERNEL_BUNDLE"
            );
        };
        module
            .portable_ptx_archive(name, *sm, ptx)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        return String::from("&[]\n");
    }
    let flags = ptx.header().ptxas_flags();
    let source = out.join(format!("{name}.assemble.ptx"));
    if !sms.is_empty() {
        fs::write(&source, ptx.source()).expect("write PTX for ptxas");
    }
    module.ptx_module(ptx).expect("package built-in PTX");
    let mut list = String::from("&[\n");
    if sms.is_empty() {
        list.push_str("]\n");
        return list;
    }
    // Match the driver SDK resolver without making host packaging depend on a GPU runtime.
    let ptxas = env::var_os("PTXAS").unwrap_or_else(|| {
        ["CUDA_HOME", "CUDA_PATH", "CUDA_ROOT", "CUDA_TOOLKIT_ROOT_DIR"]
            .into_iter()
            .find_map(|key| env::var_os(key).filter(|value| !value.is_empty()))
            .map_or_else(
                || "ptxas".into(),
                |root| PathBuf::from(root).join("bin/ptxas").into_os_string(),
            )
    });
    for sm in sms {
        let path = clumsy_kernels_artifact::ImageStore::new(out)
            .image_path(name, clumsy_kernels_artifact::Backend::Cuda, &format!("sm_{sm}"))
            .expect("assembled image target");
        let file = path.file_name().unwrap().to_str().unwrap();
        let output = std::process::Command::new(&ptxas)
            .args(flags)
            .arg(format!("-arch=sm_{sm}"))
            .arg(&source)
            .arg("-o")
            .arg(out.join(&file))
            .output()
            .unwrap_or_else(|error| panic!("run ptxas for {file}: {error}; set PTXAS or install the CUDA toolkit"));
        assert!(
            output.status.success(),
            "ptxas failed for {file} ({}):\n{}",
            output.status,
            clumsy_simd::utf8::from_utf8_lossy(&output.stderr)
        );
        list.push_str(&format!(
            "    CubinImage {{ sm: {sm}, image: include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{file}\")) }},\n"
        ));
    }
    list.push_str("]\n");
    list
}
#[cfg(feature = "hip")]
#[path = "build/hip.rs"]
mod hip;
