//! AMD image orchestration shared by the installed tool and workspace frontend.
use crate::{
    hsa::{
        self,
        BuildHsa,
        BuiltHsa,
        HsaRequest,
        Plugin,
        Wave,
        parse_gpu,
    },
    toolchain::{
        capture,
        tool,
    },
};
use anyhow::{
    Result,
    ensure,
};
use clap::Args;
use std::{
    fs,
    path::{
        Path,
        PathBuf,
    },
    process::Command,
};
#[derive(Args, Debug, Clone)]
pub struct Options {
    /// Device package or workspace manifest.
    #[arg(long, default_value = "Cargo.toml")]
    pub manifest_path: PathBuf,
    /// Scratch directory for compiler outputs and logs.
    #[arg(long)]
    pub target_dir: Option<PathBuf>,
    #[arg(long)]
    pub locked: bool,
    #[arg(long)]
    pub offline: bool,
    /// Publish loader-shaped images and receipts to this directory, including selections.
    #[arg(long)]
    pub out_dir: Option<PathBuf>,
    /// Clean the shared Cargo target directory once after publishing all images.
    #[arg(long)]
    pub clean: bool,
    /// Comma-separated AMD processors, for example gfx1036,gfx1201; built concurrently.
    #[arg(long="gfx",env="PYTORCH_ROCM_ARCH",value_parser=parse_gpus)]
    pub gpu: String,
    /// Publish one solid tar.zst per module containing every requested processor.
    #[arg(long)]
    pub distribution: bool,
    /// Rustup toolchain for device metadata and compilation, independent of the author tool.
    #[arg(long)]
    pub toolchain: Option<String>,
    /// Native wave width and default cooperative extent. auto probes the compiler's target default.
    #[arg(long,value_enum,default_value_t=Wave::Auto)]
    pub wave: Wave,
    /// Optimization level for AMDGPU device code only; host and CUDA builds are unchanged.
    #[arg(long,default_value_t=3,value_parser=clap::value_parser!(u8).range(0..=3))]
    pub opt_level: u8,
    /// Emit device line tables for source-correlated profiling without changing optimization.
    #[arg(long)]
    pub line_info: bool,
    /// Enable device debug assertions, independently of debug information and panic messages.
    #[arg(long)]
    pub debug_assertions: bool,
    /// Link OCML math with device LTO; publish to the separate vendor-math image store.
    #[arg(long)]
    pub vendor_math: bool,
    /// Device-package Cargo features, e.g. kernel-udiv,dtype-f64. Selected images
    /// stay in release/selected instead of replacing the full published catalogue.
    #[arg(long, value_delimiter = ',')]
    pub features: Vec<String>,
    /// LLVM pass plugin marking atomics as coarse-grained device memory, so AMD
    /// min/max/bitwise atomics lower natively instead of compare-swap loops, and
    /// declaring the largest workgroup to each kernel, so registers are budgeted
    /// for it. Required for static shared_memory! declarations; missing or mismatched
    /// LLVM support fails early. Defaults to off outside the workspace frontend.
    #[arg(long, value_enum)]
    pub plugin: Option<Plugin>,
    /// Lower NoAlias loads with the LLVM plugin. Defaults to off in the installed
    /// command; xtask enables it unless --plugin off is selected.
    #[arg(long, num_args=0..=1, default_missing_value="true")]
    pub noalias: Option<bool>,
    /// Largest workgroup an unmarked entry of the package launches, declared to LLVM by
    /// the plugin (gfx10 then budgets 256 VGPRs for 256 lanes or fewer, 128 for
    /// 1024). Uses package image metadata when omitted, otherwise the frontend default.
    /// 0 leaves LLVM's 1024, as does --plugin off.
    #[arg(long)]
    pub flat_work_group_size: Option<u32>,
    /// LLVM's unroll threshold for loops over private arrays, which AMDGPU
    /// otherwise raises to 2700 so the arrays become registers (and spills):
    /// uses package image metadata when omitted; 0 keeps AMDGPU's.
    #[arg(long)]
    pub unroll_threshold_private: Option<u32>,
    /// Device family package to build; its lib must compile for amdgcn with no default features.
    #[arg(short = 'p', long)]
    pub package: Option<String>,
    /// Module name for working outputs and target-qualified image-store files.
    /// Uses package image metadata when omitted, then the package name.
    #[arg(long)]
    pub name: Option<String>,
}
fn parse_gpus(value: &str) -> Result<String> {
    let mut targets = Vec::new();
    let value = value.trim();
    ensure!(
        !value.is_empty() && value.split([',', ';']).all(|part| !part.trim().is_empty()),
        "expected an AMD gfx processor in every target-list position"
    );
    for value in value
        .split(|c: char| c == ',' || c == ';' || c.is_ascii_whitespace())
        .filter(|s| !s.is_empty())
    {
        let target = parse_gpu(value)?;
        if targets.contains(&target) {
            anyhow::bail!("duplicate processor {target}");
        }
        targets.push(target);
    }
    ensure!(
        !targets.is_empty(),
        "--gfx or PYTORCH_ROCM_ARCH must name at least one gfx processor"
    );
    Ok(targets.join(","))
}
pub fn build(root: &Path, options: Options) -> Result<Vec<Vec<BuiltHsa>>> {
    build_requests(root, options, &[], None)
}
/// Build the explicitly selected libraries. Frontend defaults never select packages here.
pub fn build_requests(
    root: &Path,
    options: Options,
    requests: &[HsaRequest],
    default_bound: Option<u32>,
) -> Result<Vec<Vec<BuiltHsa>>> {
    let targets: Vec<_> = options.gpu.split(',').map(str::to_owned).collect();
    ensure!(
        !options.distribution
            || options.out_dir.is_some()
            || (options.features.is_empty() && !options.debug_assertions),
        "selected distribution builds require --out-dir"
    );
    let groups = std::thread::scope(|scope| {
        let builds: Vec<_> = targets
            .iter()
            .map(|target| {
                let mut selected = options.clone();
                selected.gpu.clone_from(target);
                scope.spawn(move || build_packages(root, &selected, requests, default_bound))
            })
            .collect();
        builds
            .into_iter()
            .map(|build| build.join().expect("AMD target worker panicked"))
            .collect::<Result<Vec<_>>>()
    })?;
    if options.distribution {
        let store = options
            .out_dir
            .as_ref()
            .map(crate::ImageStore::new)
            .unwrap_or_else(|| crate::ImageStore::distribution(root, options.vendor_math));
        let mut modules = std::collections::BTreeMap::<&str, Vec<crate::archive::ArchiveInput<'_>>>::new();
        for (target, built) in targets.iter().zip(&groups) {
            for image in built {
                modules
                    .entry(&image.name)
                    .or_default()
                    .push(crate::archive::ArchiveInput {
                        target,
                        image: Some(&image.path),
                        receipt: &image.receipt,
                        ptx: None,
                    });
            }
        }
        for (name, inputs) in modules {
            let stored = store.publish_archive(name, crate::Backend::Hip, &inputs)?;
            println!(
                "HIP_DISTRIBUTION_PASS {} ({} targets)",
                stored.path.display(),
                inputs.len()
            );
        }
    }
    Ok(groups)
}
fn build_packages(
    root: &Path,
    options: &Options,
    requests: &[HsaRequest],
    default_bound: Option<u32>,
) -> Result<Vec<BuiltHsa>> {
    let artifacts = root.join(if options.vendor_math {
        "target/kernels/vendor-math"
    } else {
        "target/kernels"
    });
    // Each wave size owns its compiler cache, plugin and probe, so calls for
    // different wave sizes compile at the same time.
    let scratch = options
        .target_dir
        .clone()
        .unwrap_or_else(|| artifacts.join("amd-build"))
        .join(&options.gpu)
        .join(match options.wave {
            Wave::Auto => "wave-auto",
            Wave::Wave32 => "wave32",
            Wave::Wave64 => "wave64",
        });
    let mut build = BuildHsa::new(root.join(&options.manifest_path), &options.gpu);
    build.package = options.package.clone();
    build.name = options.name.clone();
    build.features = options.features.clone();
    if options.vendor_math {
        build.features.push("vendor-math".into());
    }
    build.wave = options.wave;
    build.opt_level = options.opt_level;
    build.line_info = options.line_info;
    build.debug_assertions = options.debug_assertions;
    build.toolchain = options.toolchain.clone();
    build.locked = options.locked;
    build.offline = options.offline;
    build.target_dir = Some(scratch.clone());
    build.plugin = options.plugin.unwrap_or(Plugin::Off);
    build.noalias = options.noalias.unwrap_or(false);
    build.unroll_threshold_private = options.unroll_threshold_private;
    build.flat_work_group_size = options.flat_work_group_size;
    let mut prepared = hsa::prepare(&build, requests, default_bound)?;
    let mut modules = Vec::new();
    prepared.output_directories(|_, name, features| {
        modules.push(name.to_owned());
        let ggml = features.iter().any(|f| f == "ggml");
        let mut directory = artifacts
            .join(name)
            .join(&options.gpu)
            .join(if ggml { "release-ggml" } else { "release" });
        if !options.features.is_empty() || options.debug_assertions {
            directory.push("selected");
        }
        directory
    });
    // Metadata and name checks precede all output creation. Ownership then spans
    // compilation, publication and --clean, including the plugin and probe.
    fs::create_dir_all(&scratch)?;
    let lock = fs::File::create(scratch.join("build.lock"))?;
    lock.lock()?;
    // A module's working directory and implicit store file do not name the wave
    // size, so calls that build the same module wait for each other here. Name
    // order keeps overlapping calls from deadlocking.
    modules.sort();
    modules.dedup();
    let mut owned = Vec::with_capacity(modules.len());
    for module in &modules {
        let directory = artifacts.join(module).join(&options.gpu);
        fs::create_dir_all(&directory)?;
        let lock = fs::File::create(directory.join("build.lock"))?;
        lock.lock()?;
        owned.push(lock);
    }
    let store = if options.distribution {
        None
    } else {
        crate::ImageStore::for_build(
            root,
            options.vendor_math,
            !options.features.is_empty() || options.debug_assertions,
            options.out_dir.as_deref(),
        )
    };
    let mut images = prepared.build()?;
    for built in &mut images {
        if let Some(store) = &store {
            let image = store.publish(
                &built.name,
                crate::Backend::Hip,
                &options.gpu,
                &fs::read(&built.path)?,
                &fs::read(&built.receipt)?,
            )?;
            println!("published image: {}", image.path.display());
            built.path = std::path::absolute(image.path)?;
            built.receipt = crate::ImageStore::receipt_path(&built.path);
        } else {
            println!("selected image: {}", built.path.display());
        }
    }
    if options.clean {
        let mut clean = Command::new(tool("CARGO", "cargo"));
        clean
            .current_dir(root)
            .args(["clean", "--locked", "--target-dir"])
            .arg(scratch.join("cargo"));
        capture(&mut clean, &scratch, "cargo-clean")?;
    }
    Ok(images)
}
