//! Native Rust AMD family build (unary by default), independent of Cargo's build-std/artifact-edge bug.
//! <https://doc.rust-lang.org/rustc/platform-support/amdgcn-amd-amdhsa.html>
use super::{
    Family,
    capture,
    tool,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clap::Args;
use clumsy_kernels_artifact::hsa::{
    self,
    BuildHsa,
    BuiltHsa,
    HsaRequest,
    Plugin,
    Wave,
    parse_gpu,
};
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
    /// Built-in families, repeatable or comma-separated (unary by default).
    #[arg(long,value_enum,value_delimiter=',',conflicts_with_all=["package","all_families"])]
    family: Vec<Family>,
    /// Build every family in the shared catalogue.
    #[arg(long,conflicts_with_all=["family","package","name"])]
    all_families: bool,
    /// Publish loader-shaped images and receipts to this directory, including selections.
    #[arg(long)]
    out_dir: Option<PathBuf>,
    /// Clean the shared Cargo target directory once after publishing all images.
    #[arg(long)]
    clean: bool,
    /// Comma-separated AMD processors, for example gfx1036,gfx1201; built concurrently.
    #[arg(long="gfx",value_parser=parse_gpus)]
    gpu: String,
    /// Publish one solid tar.zst per module containing every requested processor.
    #[arg(long)]
    distribution: bool,
    /// Rustup toolchain for device metadata and compilation, independent of the author tool.
    #[arg(long)]
    toolchain: Option<String>,
    /// Native wave width and default cooperative extent. auto probes the compiler's target default.
    #[arg(long,value_enum,default_value_t=Wave::Auto)]
    wave: Wave,
    /// Optimization level for AMDGPU device code only; host and CUDA builds are unchanged.
    #[arg(long,default_value_t=3,value_parser=clap::value_parser!(u8).range(0..=3))]
    opt_level: u8,
    /// Emit device line tables for source-correlated profiling without changing optimization.
    #[arg(long)]
    line_info: bool,
    /// Enable device debug assertions, independently of debug information and panic messages.
    #[arg(long)]
    debug_assertions: bool,
    /// Run the package's own ignored HIP suite on device zero after building:
    /// clumsy-tensor's after building all three pointwise families, clumsy-misc's for clumsy-misc-kernels.
    #[arg(long)]
    test: bool,
    /// Link OCML math with device LTO; publish to the separate vendor-math image store.
    #[arg(long)]
    vendor_math: bool,
    /// Include packed GGML entries and the nn family's `paged::q8` entries when building all families.
    #[arg(long)]
    ggml: bool,
    /// Device-package Cargo features, e.g. kernel-udiv,dtype-f64. Selected images
    /// stay in release/selected instead of replacing the full published catalogue.
    #[arg(long,value_delimiter=',',conflicts_with_all=["all_families","test"])]
    features: Vec<String>,
    /// LLVM pass plugin marking atomics as coarse-grained device memory, so AMD
    /// min/max/bitwise atomics lower natively instead of compare-swap loops, and
    /// declaring the largest workgroup to each kernel, so registers are budgeted
    /// for it. Required for static shared_memory! declarations; missing or mismatched
    /// LLVM support fails early. off never uses it.
    #[arg(long,value_enum,default_value_t=Plugin::Require)]
    plugin: Plugin,
    /// Lower NoAlias loads when the LLVM plugin is enabled.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    noalias: bool,
    /// Largest workgroup an unmarked entry of the package launches, declared to LLVM by
    /// the plugin (gfx10 then budgets 256 VGPRs for 256 lanes or fewer, 128 for
    /// 1024). Uses package image metadata when omitted, otherwise 256.
    /// 0 leaves LLVM's 1024, as does --plugin off.
    #[arg(long)]
    flat_work_group_size: Option<u32>,
    /// LLVM's unroll threshold for loops over private arrays, which AMDGPU
    /// otherwise raises to 2700 so the arrays become registers (and spills):
    /// uses package image metadata when omitted; 0 keeps AMDGPU's.
    #[arg(long)]
    unroll_threshold_private: Option<u32>,
    /// Device family package to build; its lib must compile for amdgcn with no default features.
    #[arg(long)]
    package: Option<String>,
    /// Module name for working outputs and target-qualified image-store files.
    /// Uses package image metadata when omitted, then the package name.
    #[arg(long)]
    name: Option<String>,
}
fn parse_gpus(value: &str) -> Result<String, String> {
    let mut targets = Vec::new();
    for value in value.split(',') {
        let target = parse_gpu(value).map_err(|error| error.to_string())?;
        if targets.contains(&target) {
            return Err(format!("duplicate processor {target}"));
        }
        targets.push(target);
    }
    Ok(targets.join(","))
}
pub fn build(root: &Path, options: Options) -> Result<()> {
    ensure!(
        !options.test || !options.all_families,
        "--test requires one supported package, not --all-families"
    );
    let mut packages = if options.all_families {
        Family::all_for_build(options.ggml).map(Family::package).collect()
    } else if !options.family.is_empty() {
        ensure!(
            options.family.len() == 1 || (options.name.is_none() && options.features.is_empty() && !options.test),
            "multiple explicit families cannot use --name, --features or --test"
        );
        let mut selected = Vec::new();
        for family in &options.family {
            let package = family.package();
            ensure!(!selected.contains(&package), "duplicate family {}", family.name());
            selected.push(package);
        }
        selected
    } else {
        vec![options.package.clone().unwrap_or_else(|| Family::Unary.package())]
    };
    if options.test
        && packages.iter().any(|p| {
            matches!(
                p.as_str(),
                "clumsy-kernels-unary" | "clumsy-kernels-binary" | "clumsy-kernels-ternary"
            )
        })
    {
        ensure!(
            options.name.is_none(),
            "--test builds all three pointwise images and cannot use one custom --name"
        );
        packages = [Family::Unary, Family::Binary, Family::Ternary]
            .into_iter()
            .map(|family| family.package())
            .collect();
    }
    ensure!(
        !options.ggml
            || packages
                .iter()
                .any(|p| matches!(p.as_str(), "clumsy-kernels-ggml" | "clumsy-kernels-nn")),
        "--ggml requires ggml/nn or --all-families"
    );
    for package in &packages {
        ensure!(
            !options.test || hardware_suite(package).is_some(),
            "--test runs a package's own HIP suite; clumsy-kernels-unary and clumsy-misc-kernels have one"
        );
    }
    let targets: Vec<_> = options.gpu.split(',').map(str::to_owned).collect();
    ensure!(!options.test || targets.len() == 1, "--test requires one --gfx target");
    ensure!(
        !options.test || !options.distribution,
        "--test takes loose images; verify a distribution through its consumer"
    );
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
                let packages = &packages;
                scope.spawn(move || build_packages(root, &selected, packages))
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
            .map(clumsy_kernels_artifact::ImageStore::new)
            .unwrap_or_else(|| clumsy_kernels_artifact::ImageStore::distribution(root, options.vendor_math));
        let mut modules =
            std::collections::BTreeMap::<&str, Vec<clumsy_kernels_artifact::archive::ArchiveInput<'_>>>::new();
        for (target, built) in targets.iter().zip(&groups) {
            for image in built {
                modules
                    .entry(&image.name)
                    .or_default()
                    .push(clumsy_kernels_artifact::archive::ArchiveInput {
                        target,
                        image: Some(&image.path),
                        receipt: &image.receipt,
                        ptx: None,
                    });
            }
        }
        for (name, inputs) in modules {
            let stored = store.publish_archive(name, clumsy_kernels_artifact::Backend::Hip, &inputs)?;
            println!(
                "HIP_DISTRIBUTION_PASS {} ({} targets)",
                stored.path.display(),
                inputs.len()
            );
        }
    }
    if options.test {
        test_one(root, &options, &packages[0], &groups[0])?;
    }
    Ok(())
}
/// The ignored host tests that exercise a device package's published image on
/// the GPU, run against a fresh host target directory with the slot override
/// cleared: one named integration test, or every test target of the package.
struct HardwareSuite {
    package: &'static str,
    features: &'static str,
    test: Option<&'static str>,
    slot_override: &'static str,
}
fn hardware_suite(package: &str) -> Option<HardwareSuite> {
    match package {
        "clumsy-kernels-unary" | "clumsy-kernels-binary" | "clumsy-kernels-ternary" => Some(HardwareSuite {
            package: "clumsy-tensor",
            features: "hip",
            test: Some("hip"),
            slot_override: "CLUMSY_AMDGPU_UNARY",
        }),
        "clumsy-misc-kernels" => Some(HardwareSuite {
            package: "clumsy-misc",
            features: "zstd,bpe,hip",
            test: None,
            slot_override: "CLUMSY_AMDGPU_MISC",
        }),
        _ => None,
    }
}
fn build_packages(root: &Path, options: &Options, packages: &[String]) -> Result<Vec<BuiltHsa>> {
    let artifacts = root.join(if options.vendor_math {
        "target/kernels/vendor-math"
    } else {
        "target/kernels"
    });
    // Each wave size owns its compiler cache, plugin and probe, so calls for
    // different wave sizes compile at the same time.
    let scratch = artifacts.join("amd-build").join(&options.gpu).join(match options.wave {
        Wave::Auto => "wave-auto",
        Wave::Wave32 => "wave32",
        Wave::Wave64 => "wave64",
    });
    let requests: Vec<_> = packages
        .iter()
        .map(|package| {
            let ggml = package == "clumsy-kernels-ggml" || (options.ggml && package == "clumsy-kernels-nn");
            let mut features = options.features.clone();
            if options.vendor_math {
                features.push("vendor-math".into());
            }
            if ggml {
                features.push("ggml".into());
            }
            HsaRequest {
                package: package.clone(),
                name: options.name.clone(),
                features,
            }
        })
        .collect();
    let mut build = BuildHsa::new(root.join("Cargo.toml"), &options.gpu);
    build.wave = options.wave;
    build.opt_level = options.opt_level;
    build.line_info = options.line_info;
    build.debug_assertions = options.debug_assertions;
    build.toolchain = options.toolchain.clone();
    build.locked = true;
    build.target_dir = Some(scratch.clone());
    build.plugin = options.plugin;
    build.noalias = options.noalias && options.plugin != Plugin::Off;
    build.unroll_threshold_private = options.unroll_threshold_private;
    build.flat_work_group_size = options.flat_work_group_size;
    let mut prepared = hsa::prepare_libraries(&build, &requests, Some(256))?;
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
        clumsy_kernels_artifact::ImageStore::for_build(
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
                clumsy_kernels_artifact::Backend::Hip,
                &options.gpu,
                &fs::read(&built.path)?,
                &fs::read(&built.receipt)?,
            )?;
            println!("published image: {}", image.path.display());
            built.path = std::path::absolute(image.path)?;
            built.receipt = clumsy_kernels_artifact::ImageStore::receipt_path(&built.path);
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
fn test_one(root: &Path, options: &Options, package: &str, images: &[BuiltHsa]) -> Result<()> {
    let built = images
        .iter()
        .find(|built| built.package == package)
        .context("missing built test image")?;
    let directory = &built.directory;
    if let Some(suite) = hardware_suite(package) {
        let mut tests = Command::new(tool("CARGO", "cargo"));
        let features = if options.vendor_math {
            format!("{},vendor-math", suite.features)
        } else {
            suite.features.to_owned()
        };
        tests
            .current_dir(root)
            .args(["test", "--locked", "-p", suite.package, "--features", &features]);
        match suite.test {
            Some(test) => {
                tests.args(["--test", test]);
            }
            None => {
                tests.arg("--tests");
            }
        }
        tests
            .arg("--target-dir")
            .arg(directory.join("host"))
            .args(["--", "--ignored", "--test-threads=1", "--nocapture"])
            .env_remove(suite.slot_override);
        // Supply each pointwise family's explicit image path to the misc packager.
        if matches!(
            package,
            "clumsy-kernels-unary" | "clumsy-kernels-binary" | "clumsy-kernels-ternary"
        ) {
            for family in [Family::Unary, Family::Binary, Family::Ternary] {
                let name = family.name();
                tests.env(
                    format!("CLUMSY_AMDGPU_{}", name.to_ascii_uppercase()),
                    &images
                        .iter()
                        .find(|built| built.package == family.package())
                        .context("missing pointwise test image")?
                        .path,
                );
            }
        } else {
            tests.env(suite.slot_override, &built.path);
        }
        let output = capture(&mut tests, directory, "hip-tests")?;
        print!("{}", clumsy_simd::utf8::from_utf8_lossy(&output.stdout));
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn workspace_defaults_stay_local_to_xtask() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            build: Options,
        }
        let default = Cli::try_parse_from(["amdgpu", "--gfx", "gfx1201"]).unwrap().build;
        assert_eq!(default.plugin, Plugin::Require);
        assert!(Cli::try_parse_from(["amdgpu", "--gfx", "gfx1201", "--plugin", "auto"]).is_err());
        assert_eq!(default.toolchain, None);
        assert_eq!(
            Cli::try_parse_from([
                "amdgpu",
                "--gfx",
                "gfx1201",
                "--toolchain",
                "nightly-x86_64-pc-windows-gnullvm"
            ])
            .unwrap()
            .build
            .toolchain
            .as_deref(),
            Some("nightly-x86_64-pc-windows-gnullvm")
        );
        assert_eq!(default.wave, Wave::Auto);
        assert_eq!(default.opt_level, 3);
        assert_eq!(
            Cli::try_parse_from(["amdgpu", "--gfx", "gfx1201", "--opt-level", "2"])
                .unwrap()
                .build
                .opt_level,
            2
        );
        assert!(Cli::try_parse_from(["amdgpu", "--gfx", "gfx1201", "--opt-level", "4"]).is_err());
        assert!(!default.line_info);
        assert!(!default.debug_assertions);
        assert!(
            Cli::try_parse_from(["amdgpu", "--gfx", "gfx1201", "--debug-assertions"])
                .unwrap()
                .build
                .debug_assertions
        );
        assert!(
            Cli::try_parse_from(["amdgpu", "--gfx", "gfx1201", "--line-info"])
                .unwrap()
                .build
                .line_info
        );
        assert!(!default.clean);
        assert!(!default.vendor_math);
        assert!(default.features.is_empty());
        let all = Cli::try_parse_from(["amdgpu", "--gfx", "gfx1201", "--all-families", "--clean"])
            .unwrap()
            .build;
        assert!(all.all_families && all.clean);
        let selected = Cli::try_parse_from(["amdgpu", "--gfx", "gfx1201", "--features", "kernel-udiv,dtype-f64"])
            .unwrap()
            .build;
        assert_eq!(selected.features, ["kernel-udiv", "dtype-f64"]);
        assert!(
            Cli::try_parse_from([
                "amdgpu",
                "--gfx",
                "gfx1201",
                "--all-families",
                "--features",
                "kernel-udiv"
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from(["amdgpu", "--gfx", "gfx1201", "--vendor-math"])
                .unwrap()
                .build
                .vendor_math
        );
        assert_eq!(
            Cli::try_parse_from(["amdgpu", "--gfx", "gfx1201", "--plugin", "off"])
                .unwrap()
                .build
                .plugin,
            Plugin::Off
        );
        assert_eq!(default.flat_work_group_size, None);
        assert_eq!(default.unroll_threshold_private, None);
        let zero = Cli::try_parse_from([
            "amdgpu",
            "--gfx",
            "gfx1201",
            "--flat-work-group-size",
            "0",
            "--unroll-threshold-private",
            "0",
        ])
        .unwrap()
        .build;
        assert_eq!(zero.flat_work_group_size, Some(0));
        assert_eq!(zero.unroll_threshold_private, Some(0));
    }
    #[test]
    fn explicit_batches_select_distinct_families() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            build: Options,
        }
        let parse = |args: &[&str]| {
            Cli::try_parse_from(["amdgpu", "--gfx", "gfx1201"].into_iter().chain(args.iter().copied()))
                .unwrap()
                .build
        };
        assert_eq!(
            parse(&["--family", "nn,ggml", "--family", "reduce"]).family,
            [Family::Nn, Family::Ggml, Family::Reduce]
        );
        let err = build(Path::new("."), parse(&["--family", "nn,nn"])).unwrap_err();
        assert!(err.to_string().contains("duplicate family"));
    }
}
