//! Locate a published AMD family code object, validate it and embed it.
//! https://llvm.org/docs/AMDGPUUsage.html#code-object-metadata
use clumsy_kernels_artifact::{
    Backend,
    ImageStore,
    ModuleBuilder,
    StoredImage,
    hsaco,
};
use std::{
    collections::BTreeMap,
    env,
    fs,
    path::{
        Path,
        PathBuf,
    },
    process::Command,
    sync::OnceLock,
};

// Resolve precedence before opening store images. A displaced file may be stale
// or invalid; it contributes neither bytes nor symbols to this build.
fn selected(name: &str, images: &[StoredImage], explicit: Option<(String, PathBuf)>) -> Vec<(String, PathBuf)> {
    let mut paths: BTreeMap<_, _> = images
        .iter()
        .filter(|image| image.module == name && image.backend == Backend::Hip)
        .map(|image| (image.target.clone(), image.path.clone()))
        .collect();
    if let Some((gfx, path)) = explicit {
        paths.insert(gfx, path);
    }
    paths.into_iter().collect()
}

/// Embed every chosen processor for a required family. An explicit family file
/// replaces the store entry for its processor and preserves other processors.
/// Once an image of any required family is supplied to the build, every required
/// family must have one. With none supplied the family embeds nothing and takes its image at run time.
pub fn embed(name: &str, images: &[StoredImage], supplied: bool, module: &mut ModuleBuilder) -> Vec<String> {
    let variable = format!("CLUMSY_AMDGPU_{}", name.to_uppercase());
    let explicit = explicit_image(name);
    let paths = selected(
        name,
        images,
        explicit.as_ref().map(|(gfx, path, _)| (gfx.clone(), path.clone())),
    );
    if paths.is_empty() && !supplied {
        return Vec::new();
    }
    assert!(
        !paths.is_empty(),
        "no AMD {name} image in the selected image store; run {}, or set {variable}",
        crate::amd_rebuild("<gfx>")
    );
    let mut processors = Vec::new();
    for (gfx, path) in paths {
        let bytes = if let Some((_, _, bytes)) = explicit.as_ref().filter(|(_, chosen, _)| chosen == &path) {
            bytes.clone()
        } else {
            fs::read(&path).unwrap_or_else(|error| {
                panic!(
                    "read AMD {name} {}: {error}; run {}",
                    path.display(),
                    crate::amd_rebuild(&gfx)
                )
            })
        };
        let (declared, _) =
            hsaco::entries(&bytes).unwrap_or_else(|error| panic!("AMD {name} {}: {error}", path.display()));
        assert_eq!(
            hsaco::gfx(&declared),
            gfx,
            "AMD {} targets another processor",
            path.display()
        );
        verify(name, &path, &gfx, &bytes);
        module
            .hsa_bytes(&path, &bytes)
            .unwrap_or_else(|error| panic!("package AMD {name}: {error}"));
        processors.push(gfx);
    }
    processors
}

/// Whether the family names an explicit image file.
pub fn overridden(name: &str) -> bool {
    explicit_path(name).1.is_some()
}

// The family's variable and the file it names. Cargo reruns the script when the
// variable changes.
fn explicit_path(name: &str) -> (String, Option<PathBuf>) {
    let variable = format!("CLUMSY_AMDGPU_{}", name.to_uppercase());
    println!("cargo::rerun-if-env-changed={variable}");
    let path = env::var_os(&variable).map(PathBuf::from);
    (variable, path)
}

fn explicit_image(name: &str) -> Option<(String, PathBuf, Vec<u8>)> {
    let (variable, path) = explicit_path(name);
    println!("cargo::rerun-if-changed=build/hip.rs");
    path.map(|path| {
        let bytes = fs::read(&path)
            .unwrap_or_else(|error| panic!("read AMD {name} {}: {error}; check {variable}", path.display()));
        let (target, _) = hsaco::entries(&bytes)
            .unwrap_or_else(|error| panic!("AMD {name} {}: {error}; check {variable}", path.display()));
        (hsaco::gfx(&target).to_owned(), path, bytes)
    })
}

/// Validate author-produced metadata without unpacking native payloads. A raw
/// family override displaces only its own processor before receipt admission.
pub fn embed_archive(
    name: &str,
    stored: &clumsy_kernels_artifact::archive::StoredArchive,
    module: &mut ModuleBuilder,
) -> Vec<String> {
    let explicit = explicit_image(name);
    let record = stored.metadata().unwrap_or_else(|error| panic!("AMD {name}: {error}"));
    let required = if cfg!(feature = "ggml") && matches!(name, "nn" | "ggml") {
        "ggml"
    } else {
        ""
    };
    let mut processors = Vec::new();
    for image in &record.images {
        if explicit
            .as_ref()
            .is_some_and(|(gfx, _, _)| gfx == image.target.as_ref())
        {
            continue;
        }
        clumsy_kernels_artifact::check_package_selection(image.package_features.as_deref(), required)
            .and_then(|()| {
                hsaco::check_receipt(
                    &image.build,
                    &hsaco::Embedding {
                        name,
                        gfx: &image.target,
                        bytes: image.bytes,
                        vendor_math: cfg!(feature = "vendor-math"),
                        rustc: rustc_version(),
                    },
                )
            })
            .unwrap_or_else(|error| {
                panic!(
                    "AMD {name} {}: {error}; run {}",
                    image.target,
                    crate::amd_rebuild(&image.target)
                )
            });
        processors.push(image.target.to_string());
    }
    let excluded: Vec<_> = explicit.as_ref().map(|(gfx, _, _)| gfx.as_str()).into_iter().collect();
    module
        .archive(&stored.path, &excluded)
        .unwrap_or_else(|error| panic!("package AMD {name}: {error}"));
    if let Some((gfx, path, bytes)) = explicit {
        verify(name, &path, &gfx, &bytes);
        module
            .hsa_bytes(path, &bytes)
            .unwrap_or_else(|error| panic!("package AMD {name}: {error}"));
        processors.push(gfx);
    }
    processors.sort();
    processors
}

fn rustc_version() -> &'static str {
    static RUSTC: OnceLock<String> = OnceLock::new();
    RUSTC.get_or_init(|| {
        let rustc = env::var_os("RUSTC").expect("Cargo names the compiler");
        let version = Command::new(&rustc)
            .arg("-vV")
            .output()
            .unwrap_or_else(|error| panic!("run {} -vV: {error}", rustc.display()));
        assert!(version.status.success(), "{} -vV failed", rustc.display());
        String::from_utf8(version.stdout).expect("UTF-8 compiler version")
    })
}

/// An embedded image must be the one its receipt describes, built by this
/// build's compiler release with this build's math selection and with the
/// features this build selects for its family.
pub fn verify(name: &str, path: &Path, gfx: &str, image: &[u8]) {
    // `built-in` requests every pointwise operation and dtype. Its GGML
    // feature also enables entries in both the NN and GGML device packages.
    let required = if cfg!(feature = "ggml") && matches!(name, "nn" | "ggml") {
        "ggml"
    } else {
        ""
    };
    let record = clumsy_kernels_artifact::image_manifest(image, clumsy_kernels_artifact::ImageBackend::Hip)
        .and_then(|record| record.ok_or_else(|| "image has no compile manifest".into()))
        .and_then(|record| {
            clumsy_kernels_artifact::check_package_selection(record.package_features.as_deref(), required)
        });
    record.unwrap_or_else(|error| {
        panic!(
            "AMD {name} {}: {error}; run {}",
            path.display(),
            crate::amd_rebuild(gfx)
        )
    });
    println!("cargo::rerun-if-changed={}", ImageStore::receipt_path(path).display());
    let rustc = rustc_version();
    hsaco::verify_receipt(
        path,
        &hsaco::Embedding {
            name,
            gfx,
            bytes: image.len(),
            vendor_math: cfg!(feature = "vendor-math"),
            rustc,
        },
    )
    .unwrap_or_else(|error| panic!("AMD {name}: {error}; run {}", crate::amd_rebuild(gfx)));
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn override_replaces_only_its_processor_before_reading() {
        let images = [
            "store/binary.gfx1036.hsaco",
            "store/binary.gfx1201.hsaco",
            "store/binary.sm_90a.cubin",
            "store/nn.gfx1201.hsaco",
        ]
        .map(|path| StoredImage::from_path(path).unwrap());
        let chosen = selected("binary", &images, Some(("gfx1036".into(), "override.hsaco".into())));
        assert_eq!(
            chosen,
            [
                ("gfx1036".into(), PathBuf::from("override.hsaco")),
                ("gfx1201".into(), PathBuf::from("store/binary.gfx1201.hsaco"))
            ]
        );
        let extra = selected("binary", &images, Some(("gfx90a".into(), "extra.hsaco".into())));
        assert_eq!(extra.len(), 3);
        assert!(extra.iter().any(|(gfx, _)| gfx == "gfx90a"));
    }
    #[test]
    fn a_build_with_no_hip_image_embeds_nothing() {
        let directory = env::temp_dir().join(format!("clumsy-hip-no-store-{}", std::process::id()));
        let mut module = ModuleBuilder::at("binary", &directory, &directory).unwrap();
        assert!(embed("binary", &[], false, &mut module).is_empty());
    }
    #[test]
    #[should_panic(expected = "no AMD binary image in the selected image store")]
    fn a_supplied_catalogue_must_hold_the_family() {
        let directory = env::temp_dir().join(format!("clumsy-hip-empty-store-{}", std::process::id()));
        let mut module = ModuleBuilder::at("binary", &directory, &directory).unwrap();
        embed("binary", &[], true, &mut module);
    }
}
