//! Strict host, cross-platform and kernel checks. A failing case must not hide its neighbours.
use crate::{
    Family,
    cross,
    toolchain,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clap::{
    Args,
    ValueEnum,
};
use clumsy_rustflags::{
    Codegen,
    Gfx,
    HipLink,
    TargetProfile,
    Wave,
};
use std::{
    path::Path,
    process::Command,
};

#[derive(Args, Debug, Default)]
pub struct Options {
    /// List the configurations without running Clippy.
    #[arg(long, conflicts_with = "case")]
    list: bool,
    /// Run just one named configuration.
    #[arg(long, value_enum)]
    case: Option<Case>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum Case {
    /// Workspace default members and features, including tests and examples.
    #[value(name = "clippy-host")]
    Host,
    /// Host libraries and tests without default features or GPU backends.
    #[value(name = "clippy-host-no-backend")]
    NoBackend,
    /// Host CUDA support without HIP.
    #[value(name = "clippy-host-cuda")]
    Cuda,
    /// Host HIP support without CUDA.
    #[value(name = "clippy-host-hip")]
    Hip,
    /// Host CUDA, HIP, WGPU, GGML, fastrace and driver profiling together.
    #[value(name = "clippy-host-combined")]
    Combined,
    /// The book's CPU-only Compute, Tensor and NN libraries for wasm32-unknown-unknown.
    #[value(name = "clippy-wasm32")]
    Wasm32,
    /// Apple Silicon macOS libraries and the portable WGPU benchmark.
    #[value(name = "clippy-macos")]
    Macos,
    /// Generic AArch64 Linux compute and kernel libraries.
    #[value(name = "clippy-aarch64")]
    Aarch64,
    /// NVPTX device libraries with the workspace's SM and PTX flags.
    #[value(name = "clippy-nvptx64")]
    Nvptx64,
    /// AMDGCN device libraries for gfx1201 with wave32.
    #[value(name = "clippy-amdgcn-wave32")]
    Wave32,
    /// AMDGCN device libraries for gfx1036 with wave64.
    #[value(name = "clippy-amdgcn-wave64")]
    Wave64,
    /// Rust shader donor, before LLVM lowering and SPIR-V validation.
    #[value(name = "clippy-spirv")]
    Spirv,
}

impl Case {
    fn name(self) -> Box<str> {
        self.to_possible_value().expect("named Clippy case").get_name().into()
    }

    fn is_host(self) -> bool {
        matches!(
            self,
            Self::Host | Self::NoBackend | Self::Cuda | Self::Hip | Self::Combined
        )
    }

    fn target_dir(self, root: &Path) -> std::path::PathBuf {
        root.join("target/clippy").join(&*self.name())
    }

    fn command(self, root: &Path) -> Result<Command> {
        let mut cargo = Command::new(toolchain::tool("CARGO", "cargo"));
        cargo.current_dir(root).args([
            "clippy",
            "--locked",
            "--keep-going",
            "--quiet",
            "--message-format=short",
        ]);
        if self.is_host() {
            cargo.arg("--all-targets");
        } else {
            // Distinct Cargo stores let the two wave ABIs and other architectures
            // compile concurrently without contending with the host build.
            cargo
                .arg("--target-dir")
                .arg(self.target_dir(root))
                .args(["--lib", "--no-default-features"])
                .env_remove("RUSTFLAGS")
                .env_remove("CARGO_ENCODED_RUSTFLAGS");
        }
        if matches!(
            self,
            Self::Aarch64 | Self::Nvptx64 | Self::Wave32 | Self::Wave64 | Self::Spirv
        ) {
            cargo.args(["-p", "clumsy-compute"]);
            for &family in Family::ALL {
                let package = family.package();
                cargo.args(["-p", &package]);
                if self == Self::Aarch64 {
                    cargo.arg("--features").arg(format!("{package}/std"));
                }
            }
            cargo.args(["--features", "clumsy-kernels-ggml/ggml"]);
            if self != Self::Spirv {
                cargo.args(["--features", "clumsy-kernels-nn/ggml"]);
            }
            if matches!(self, Self::Wave32 | Self::Wave64 | Self::Nvptx64) {
                cargo.args(["-p", "clumsy-gpu-intrinsics"]);
            }
        }
        match self {
            Self::Host => {}
            Self::NoBackend | Self::Cuda | Self::Hip | Self::Combined => {
                cargo.arg("--no-default-features");
                for package in [
                    "clumsy-gpu-driver",
                    "clumsy-runtime",
                    "clumsy-compute",
                    "clumsy-kernels",
                    "clumsy-tensor",
                    "clumsy-nn",
                    "clumsy-transformer",
                ] {
                    cargo.args(["-p", package]);
                }
                if matches!(self, Self::Cuda | Self::Combined) {
                    cargo.args(["--features", "clumsy-transformer/cuda"]);
                }
                if matches!(self, Self::Hip | Self::Combined) {
                    cargo.args(["--features", "clumsy-transformer/hip"]);
                }
                if self == Self::Combined {
                    cargo.args([
                        "-p",
                        "clumsy-wgpu-backend",
                        "--features",
                        "clumsy-nn/wgpu,clumsy-transformer/ggml,clumsy-transformer/fastrace,clumsy-runtime/fastrace-enable,clumsy-gpu-driver/profiling",
                    ]);
                }
            }
            Self::Wasm32 => {
                // Lint Compute as a primary package too, as in docs/websandbox/clumsy.toml.
                cargo.args(cross::WASM32_BOOK).args(["-p", "clumsy-compute"]);
            }
            Self::Macos => {
                // Select the libraries explicitly: linting the example alone
                // would leave warnings in its dependencies out of the gate.
                cargo.args([
                    "--target",
                    cross::MACOS_TARGET,
                    "-p",
                    "clumsy-runtime",
                    "-p",
                    "clumsy-gpu-driver",
                    "-p",
                    "clumsy-wgpu-backend",
                    "-p",
                    "clumsy-tensor",
                    "--features",
                    "clumsy-tensor/wgpu",
                    "--example",
                    "clumsy-bench",
                ]);
                // Use rustc's target defaults, not the build machine's CPU.
                cargo.env("CARGO_ENCODED_RUSTFLAGS", "");
            }
            Self::Aarch64 => {
                cargo
                    .args(["--target", "aarch64-unknown-linux-gnu", "-Zbuild-std=std,panic_abort"])
                    .env("CARGO_ENCODED_RUSTFLAGS", "-Ctarget-cpu=generic");
            }
            Self::Nvptx64 => {
                cargo.args(["--target", "nvptx64-nvidia-cuda"]);
            }
            Self::Wave32 => amd(&mut cargo, "gfx1201", Wave::Wave32)?,
            Self::Wave64 => amd(&mut cargo, "gfx1036", Wave::Wave64)?,
            Self::Spirv => clumsy_kernels_artifact::spirv::configure_donor(&mut cargo),
        }
        cargo.args(["--", "-D", "warnings"]);
        Ok(cargo)
    }

    fn prerequisite(self, sysroot: &Path) -> Option<&'static str> {
        let rustlib = sysroot.join("lib/rustlib");
        match self {
            Self::Macos if !rustlib.join(cross::MACOS_TARGET).join("lib").is_dir() => {
                Some("missing aarch64-apple-darwin target; run rustup target add aarch64-apple-darwin")
            }
            Self::Macos if cross::missing_macos_cc() => Some("missing clang; set CC_aarch64_apple_darwin"),
            Self::Nvptx64 if !rustlib.join("nvptx64-nvidia-cuda/lib").is_dir() => {
                Some("missing nvptx64-nvidia-cuda target")
            }
            Self::Wasm32 | Self::Aarch64 | Self::Wave32 | Self::Wave64 | Self::Spirv
                if !rustlib.join("src/rust/library/Cargo.toml").is_file() =>
            {
                Some("missing rust-src for -Zbuild-std")
            }
            _ => None,
        }
    }
}

fn amd(cargo: &mut Command, gpu: &str, wave: Wave) -> Result<()> {
    let flags = TargetProfile::hip(Gfx::parse(gpu)?, Some(wave))
        .rustflags(&Codegen::Hip {
            opt_level: 3,
            panic: "immediate-abort",
            debug_assertions: false,
            line_info: false,
        })
        .to_string();
    // Check the plugin-enabled source paths. Clippy emits metadata, not a linked image.
    let encoded = [
        flags.as_str(),
        "--cfg=clumsy_amdgpu_plugin",
        &HipLink::Lto.rustflags().join("\x1f"),
    ]
    .join("\x1f");
    cargo
        .args([
            "--target",
            "amdgcn-amd-amdhsa",
            "-Zbuild-std=core,alloc",
            "-Zbuild-std-features=compiler-builtins-mem",
        ])
        .env("CARGO_ENCODED_RUSTFLAGS", encoded);
    Ok(())
}

enum Outcome {
    Passed,
    Unverified(&'static str),
}

fn check(command: &mut Command) -> Result<Outcome> {
    let output = command.output().context("start cargo clippy")?;
    ensure!(
        output.status.success(),
        "{}\n{}{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(Outcome::Passed)
}

pub fn run(root: &Path, options: Options) -> Result<()> {
    let cases = options
        .case
        .as_ref()
        .map_or(Case::value_variants(), std::slice::from_ref);
    if options.list {
        for case in cases {
            let value = case.to_possible_value().expect("named Clippy case");
            println!("{}\t{}", value.get_name(), value.get_help().expect("case description"));
        }
        return Ok(());
    }
    let rustc = Command::new(toolchain::tool("RUSTC", "rustc"))
        .current_dir(root)
        .args(["--print", "sysroot"])
        .output()?;
    ensure!(
        rustc.status.success(),
        "rustc --print sysroot: {}",
        String::from_utf8_lossy(&rustc.stderr)
    );
    let sysroot = Path::new(std::str::from_utf8(&rustc.stdout)?.trim());
    // The host feature sets share one Cargo lock. Give them one job, not five
    // reserved slots waiting for the same directory on a small machine.
    let targets: Vec<_> = cases.chunk_by(|a, b| a.is_host() && b.is_host()).collect();
    let results = toolchain::compile_targets(toolchain::worker_limit()?, &targets, |&target, server| {
        let mut results = Vec::with_capacity(target.len());
        for &case in target {
            println!("CLIPPY_START case={}", case.name());
            // A bad command or failed compilation is a case result, not a scheduler error.
            let result = if let Some(reason) = case.prerequisite(sysroot) {
                Ok(Outcome::Unverified(reason))
            } else {
                case.command(root).and_then(|mut command| {
                    if case == Case::Macos {
                        cross::configure_macos_c(&mut command, &case.target_dir(root).join("sysroot"))?;
                    }
                    server.configure(&mut command);
                    check(&mut command)
                })
            };
            results.push((case, result));
        }
        Ok(results)
    })?;
    report(results.into_iter().flatten())
}

fn report(results: impl IntoIterator<Item = (Case, Result<Outcome>)>) -> Result<()> {
    let mut passed = 0;
    let mut failed = Vec::new();
    let mut unverified = Vec::new();
    for (case, result) in results {
        let name = case.name();
        match result {
            Ok(Outcome::Passed) => {
                println!("CLIPPY_PASS case={name}");
                passed += 1;
            }
            Ok(Outcome::Unverified(reason)) => {
                println!("CLIPPY_UNVERIFIED case={name} reason={reason}");
                unverified.push(name);
            }
            Err(error) => {
                eprintln!("CLIPPY_FAIL case={name} (cargo xtask clippy --case {name}): {error:#}");
                failed.push(name);
            }
        }
    }
    println!(
        "CLIPPY_SUMMARY passed={passed} failed={} unverified={}",
        failed.len(),
        unverified.len()
    );
    ensure!(failed.is_empty(), "CLIPPY_SUITE_FAIL cases={}", failed.join(","));
    ensure!(
        unverified.is_empty(),
        "CLIPPY_SUITE_UNVERIFIED cases={}",
        unverified.join(",")
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Cli,
        Task,
    };
    use clap::Parser;

    #[test]
    fn each_listed_case_is_a_strict_standalone_check() {
        for &case in Case::value_variants() {
            let name = case.name();
            let cli = Cli::try_parse_from(["xtask", "clippy", "--case", &name]).unwrap();
            let Some(Task::Clippy(options)) = cli.task else {
                panic!("expected Clippy options");
            };
            assert_eq!(options.case, Some(case));
            let command = case.command(Path::new(".")).unwrap();
            let args: Vec<_> = command.get_args().map(|arg| arg.to_str().unwrap()).collect();
            assert!(args.contains(&"--locked") && args.contains(&"--keep-going"), "{name}");
            assert!(args.ends_with(&["--", "-D", "warnings"]), "{name}");
            assert_eq!(args.contains(&"--all-targets"), case.is_host(), "{name}");
            if case == Case::Macos {
                assert!(args.windows(2).any(|pair| pair == ["--target", "aarch64-apple-darwin"]));
                assert!(args.windows(2).any(|pair| pair == ["--example", "clumsy-bench"]));
                assert!(args.contains(&"--lib") && args.contains(&"clumsy-tensor/wgpu"));
                assert!(args.windows(2).any(|pair| pair == ["-p", "clumsy-runtime"]));
                assert!(!args.contains(&"clumsy-kernels-ggml/ggml"));
            } else if case == Case::Wasm32 {
                assert!(
                    args.windows(2)
                        .any(|pair| pair == ["--target", "wasm32-unknown-unknown"])
                );
                assert!(args.contains(&"--lib") && args.contains(&"--no-default-features"));
                assert!(args.contains(&"clumsy-tensor/fast-cpu-compile,clumsy-nn/fast-cpu-compile"));
                for package in ["clumsy-compute", "clumsy-tensor", "clumsy-nn"] {
                    assert!(args.windows(2).any(|pair| pair == ["-p", package]));
                }
            } else if !case.is_host() {
                assert!(args.contains(&"--lib") && args.contains(&"--target"), "{name}");
                for &family in Family::ALL {
                    assert!(args.contains(&family.package().as_str()), "{name}: {family:?}");
                }
            }
        }
        assert!(Cli::try_parse_from(["xtask", "clippy", "--case", "unknown"]).is_err());
        assert!(Cli::try_parse_from(["xtask", "clippy", "--list", "--case", "clippy-host"]).is_err());
    }

    #[test]
    fn all_failures_are_named_and_an_incomplete_matrix_never_passes() {
        let err = report([
            (Case::NoBackend, Err(anyhow::anyhow!("unused import"))),
            (Case::Cuda, Ok(Outcome::Passed)),
            (Case::Wave64, Err(anyhow::anyhow!("unnecessary cast"))),
        ])
        .unwrap_err();
        assert!(err.to_string().contains("clippy-host-no-backend,clippy-amdgcn-wave64"));
        let missing = Case::Spirv.prerequisite(Path::new("no-such-sysroot")).unwrap();
        let err = report([(Case::Spirv, Ok(Outcome::Unverified(missing)))]).unwrap_err();
        assert!(err.to_string().contains("UNVERIFIED cases=clippy-spirv"));
        let missing = Case::Macos.prerequisite(Path::new("no-such-sysroot")).unwrap();
        assert!(missing.contains("aarch64-apple-darwin"));
        report([(Case::Host, Ok(Outcome::Passed))]).unwrap();
    }
}
