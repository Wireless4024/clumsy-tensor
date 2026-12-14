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
    BuiltHsa,
    HsaRequest,
    Plugin,
};
use std::{
    path::Path,
    process::Command,
};

#[derive(Args, Debug, Clone)]
#[group(id = "WorkspaceAmdgpu")]
pub struct Options {
    #[command(flatten)]
    pub build: clumsy_kernels_artifact::amdgpu::Options,
    /// Built-in families, repeatable or comma-separated (unary by default).
    #[arg(long, value_enum, value_delimiter=',', conflicts_with_all=["package", "all_families"])]
    family: Vec<Family>,
    /// Build every built-in family.
    #[arg(long, conflicts_with_all=["family", "package", "name", "features"])]
    all_families: bool,
    /// Include packed GGML entries in ggml/nn families.
    #[arg(long)]
    ggml: bool,
    /// Run the selected package's ignored native suite after building.
    #[arg(long, conflicts_with = "features")]
    test: bool,
}
pub fn build(root: &Path, mut options: Options) -> Result<()> {
    ensure!(
        !options.test || !options.all_families,
        "--test requires one supported package, not --all-families"
    );
    options.build.plugin.get_or_insert(Plugin::Require);
    options
        .build
        .noalias
        .get_or_insert(options.build.plugin != Some(Plugin::Off));
    options.build.locked = true;
    if options.build.manifest_path != Path::new("Cargo.toml") {
        ensure!(
            options.family.is_empty() && !options.all_families && !options.test && !options.ggml,
            "an explicit --manifest-path cannot use workspace family or test selections"
        );
        return clumsy_kernels_artifact::amdgpu::build(root, options.build).map(|_| ());
    }
    options.build.manifest_path = root.join(&options.build.manifest_path);
    let mut packages = if options.all_families {
        Family::all_for_build(options.ggml).map(Family::package).collect()
    } else if !options.family.is_empty() {
        ensure!(
            options.family.len() == 1
                || (options.build.name.is_none() && options.build.features.is_empty() && !options.test),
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
        vec![options.build.package.clone().unwrap_or_else(|| Family::Unary.package())]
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
            options.build.name.is_none(),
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
    ensure!(
        !options.test || !options.build.gpu.contains(','),
        "--test requires one --gfx target"
    );
    ensure!(
        !options.test || !options.build.distribution,
        "--test takes loose images; verify a distribution through its consumer"
    );
    let requests: Vec<_> = packages
        .iter()
        .map(|package| {
            let mut features = options.build.features.clone();
            if options.build.vendor_math {
                features.push("vendor-math".into());
            }
            if package == "clumsy-kernels-ggml" || (options.ggml && package == "clumsy-kernels-nn") {
                features.push("ggml".into());
            }
            HsaRequest {
                package: package.clone(),
                name: options.build.name.clone(),
                features,
            }
        })
        .collect();
    let groups = clumsy_kernels_artifact::amdgpu::build_requests(root, options.build.clone(), &requests, Some(256))?;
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
fn test_one(root: &Path, options: &Options, package: &str, images: &[BuiltHsa]) -> Result<()> {
    let built = images
        .iter()
        .find(|built| built.package == package)
        .context("missing built test image")?;
    let directory = &built.directory;
    if let Some(suite) = hardware_suite(package) {
        let mut tests = Command::new(tool("CARGO", "cargo"));
        let features = if options.build.vendor_math {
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
    use clumsy_kernels_artifact::hsa::Wave;
    #[test]
    fn workspace_defaults_stay_local_to_xtask() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            build: Options,
        }
        let default = Cli::try_parse_from(["amdgpu", "--gfx", "gfx1201"]).unwrap().build;
        assert_eq!(default.build.plugin, None);
        assert!(Cli::try_parse_from(["amdgpu", "--gfx", "gfx1201", "--plugin", "auto"]).is_err());
        assert_eq!(default.build.toolchain, None);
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
            .build
            .toolchain
            .as_deref(),
            Some("nightly-x86_64-pc-windows-gnullvm")
        );
        assert_eq!(default.build.wave, Wave::Auto);
        assert_eq!(default.build.opt_level, 3);
        assert_eq!(
            Cli::try_parse_from(["amdgpu", "--gfx", "gfx1201", "--opt-level", "2"])
                .unwrap()
                .build
                .build
                .opt_level,
            2
        );
        assert!(Cli::try_parse_from(["amdgpu", "--gfx", "gfx1201", "--opt-level", "4"]).is_err());
        assert!(!default.build.line_info);
        assert!(!default.build.debug_assertions);
        assert!(
            Cli::try_parse_from(["amdgpu", "--gfx", "gfx1201", "--debug-assertions"])
                .unwrap()
                .build
                .build
                .debug_assertions
        );
        assert!(
            Cli::try_parse_from(["amdgpu", "--gfx", "gfx1201", "--line-info"])
                .unwrap()
                .build
                .build
                .line_info
        );
        assert!(!default.build.clean);
        assert!(!default.build.vendor_math);
        assert!(default.build.features.is_empty());
        let all = Cli::try_parse_from(["amdgpu", "--gfx", "gfx1201", "--all-families", "--clean"])
            .unwrap()
            .build;
        assert!(all.all_families && all.build.clean);
        let selected = Cli::try_parse_from(["amdgpu", "--gfx", "gfx1201", "--features", "kernel-udiv,dtype-f64"])
            .unwrap()
            .build;
        assert_eq!(selected.build.features, ["kernel-udiv", "dtype-f64"]);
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
                .build
                .vendor_math
        );
        assert_eq!(
            Cli::try_parse_from(["amdgpu", "--gfx", "gfx1201", "--plugin", "off"])
                .unwrap()
                .build
                .build
                .plugin,
            Some(Plugin::Off)
        );
        assert_eq!(default.build.flat_work_group_size, None);
        assert_eq!(default.build.unroll_threshold_private, None);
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
        assert_eq!(zero.build.flat_work_group_size, Some(0));
        assert_eq!(zero.build.unroll_threshold_private, Some(0));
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
