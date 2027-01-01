//! GPU build orchestration, not another kernel crate or export declaration.
//! <https://doc.rust-lang.org/rustc/platform-support/nvptx64-nvidia-cuda.html>
//! <https://doc.rust-lang.org/cargo/reference/profiles.html>
//! <https://docs.rs/clap/latest/clap/_derive/_tutorial/index.html>

#[cfg(debug_assertions)]
compile_error!("xtask requires debug assertions off; use `cargo xtask <command>` or `cargo build --release -p xtask`");

use anyhow::{
    Context,
    Result,
};
use clap::{
    CommandFactory,
    Parser,
    Subcommand,
    ValueEnum,
};
use std::path::{
    Path,
    PathBuf,
};

mod amdgpu;
mod clean;
mod clippy;
mod cross;
mod cuda;
mod dist;
mod features;
mod fixture;
mod gang_fault;
mod math_constants;
use clumsy_kernels_artifact::nvptx_linker;
mod release_test;
mod spirv;
use clumsy_kernels_artifact::toolchain;
use toolchain::{
    capture,
    tool,
};

#[derive(Parser, Debug)]
#[command(
    name = "cargo xtask",
    about = "Build artifacts and documentation, prepare fixtures, run checks and clean build outputs"
)]
struct Cli {
    #[command(subcommand)]
    task: Option<Task>,
}

#[derive(Subcommand, Debug)]
enum Task {
    /// Print device compiler flags for an explicit target without building.
    Rustflags(clumsy_kernels_artifact::rustflags::PrintRustflags),
    /// Prepare the native NVPTX scheduler executables and print the linker path.
    NvptxLinker {
        /// Build directory for the packaged NVPTX scheduler; defaults to this workspace.
        #[arg(long)]
        root: Option<PathBuf>,
        /// Also prepare NoAlias lowering and print its library path on a second line.
        #[arg(long)]
        noalias: bool,
    },
    /// Prepare reusable per-crate fixtures once; tests never generate them.
    Fixture,
    /// Build the interactive mdBook with the pinned WebSandbox release.
    Book {
        /// Fetch the verified kit and bake the workspace's browser libraries.
        #[arg(long, required = true)]
        websandbox: bool,
        /// Serve the generated book on loopback with cross-origin isolation.
        #[arg(long)]
        serve: bool,
    },
    /// Lint the host feature sets, macOS, Wasm and cross-compiled kernels, or one named case.
    Clippy(clippy::Options),
    /// Run the fixed pre-release suite, or a single named case.
    Test(release_test::Options),
    /// Build and smoke-test a source-backed binary release archive.
    Dist(dist::Options),
    /// Remove this checkout's root and nested Cargo target directories.
    Clean(clean::Options),
    /// Regenerate constants or check them and the exact-rational Bernoulli cache.
    MathConstants(math_constants::Options),
    /// Check device-selection features and forwarding against the export tables.
    Features(features::Options),
    /// Check a Windows or macOS target's prerequisites, then build host code for it.
    Cross(cross::Options),
    /// Build built-in or downstream CUDA kernel artifacts.
    #[command(after_help = clumsy_kernels_artifact::cuda::HELP)]
    Cuda(cuda::Options),
    /// Build one or all native AMD families for an explicit gfx processor.
    Amdgpu(amdgpu::Options),
    /// Build the WGPU provider's shader entries (SPIR-V and WGSL) into the image store.
    Spirv(spirv::Options),
    /// Hurt a gang from outside and time how it ends, beside what its guide says.
    GangFault(gang_fault::Options),
}

include!("../../clumsy-kernels/families.rs");
macro_rules! families {
    ($($variant:ident => $constant:ident($package:ident, $alias:ident, $name:literal)),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
        enum Family { $($variant),+ }
        impl Family {
            const ALL: &'static [Self] = &[$(Self::$variant),+];
            const fn name(self) -> &'static str { match self { $(Self::$variant => $name),+ } }
            fn package(self) -> String { format!("clumsy-kernels-{}", self.name()) }
        }
    };
}
kernel_families!(families);

impl Family {
    fn all_for_build(ggml: bool) -> impl Iterator<Item = Self> {
        Self::ALL.iter().copied().filter(move |&f| ggml || f != Self::Ggml)
    }
}

fn main() -> Result<()> {
    let Some(task) = Cli::parse().task else {
        Cli::command().print_help()?;
        println!();
        return Ok(());
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .context("xtask must be a workspace member")?;
    match task {
        Task::Rustflags(options) => {
            print!("{}", options.render()?);
            Ok(())
        }
        Task::NvptxLinker {
            root: selected,
            noalias,
        } => {
            let root = selected.as_deref().unwrap_or(root);
            let rustc = tool("RUSTC", "rustc");
            let linker = nvptx_linker::prepare(root, &rustc)?;
            let plugin = noalias
                .then(|| nvptx_linker::prepare_plugin(root, &rustc))
                .transpose()?;
            println!("{}", linker.display());
            if let Some(plugin) = plugin {
                println!("{}", plugin.display());
            }
            Ok(())
        }
        Task::Fixture => fixture::run(root),
        Task::Book { serve, .. } => {
            let mut command = std::process::Command::new("python3");
            command.current_dir(root).args(["-I", "docs/websandbox/build.py"]);
            if serve {
                command.arg("--serve");
            }
            let status = command.status().context("run docs/websandbox/build.py")?;
            anyhow::ensure!(status.success(), "WebSandbox book build failed: {status}");
            Ok(())
        }
        Task::Clippy(options) => clippy::run(root, options),
        Task::Test(options) => release_test::run(root, options),
        Task::Dist(options) => dist::run(root, options),
        Task::Clean(options) => clean::run(root, options),
        Task::MathConstants(options) => math_constants::run(root, options),
        Task::Features(options) => features::run(root, options),
        Task::Cross(options) => cross::run(root, options),
        Task::GangFault(options) => gang_fault::run(root, options),
        Task::Amdgpu(options) => amdgpu::build(root, options),
        Task::Spirv(options) => spirv::build(root, options),
        Task::Cuda(options) => cuda::build(root, options),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn amd_distribution_preflight_keeps_workspace_test_policy() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("amd-distribution-preflight-{}", std::process::id()));
        assert!(!root.exists());
        for (args, expected) in [
            (&["amdgpu", "--gfx", "gfx1036,gfx1201", "--test"][..], "one --gfx"),
            (
                &["amdgpu", "--gfx", "gfx1201", "--test", "--distribution"][..],
                "loose images",
            ),
            (
                &[
                    "amdgpu",
                    "--gfx",
                    "gfx1201",
                    "--features",
                    "kernel-add",
                    "--distribution",
                ][..],
                "require --out-dir",
            ),
        ] {
            let Task::Amdgpu(options) = Cli::try_parse_from(std::iter::once("xtask").chain(args.iter().copied()))
                .unwrap()
                .task
                .unwrap()
            else {
                unreachable!()
            };
            let error = amdgpu::build(&root, options).unwrap_err();
            assert!(error.to_string().contains(expected), "{error:#}");
            assert!(!root.exists(), "preflight started a build");
        }
    }

    #[test]
    fn family_selectors_reject_conflicts_before_compilation() {
        for args in [
            &["amdgpu", "--gfx", "gfx1036", "--family", "data", "--package", "custom"][..],
            &["amdgpu", "--gfx", "gfx1036", "--all-families", "--name", "alias"],
            &["amdgpu", "--gfx", "gfx1036", "--all-families", "--family", "nn"],
        ] {
            assert!(Cli::try_parse_from(std::iter::once("xtask").chain(args.iter().copied())).is_err());
        }
        let root = std::env::temp_dir().join(format!("clumsy-family-preflight-{}", std::process::id()));
        assert!(!root.exists());
        for args in [
            &["amdgpu", "--gfx", "gfx1036", "--all-families", "--test"][..],
            &["amdgpu", "--gfx", "gfx1036", "--test", "--name", "alias"],
            &["amdgpu", "--gfx", "gfx1036", "--name", "../escape"],
        ] {
            let task = Cli::try_parse_from(std::iter::once("xtask").chain(args.iter().copied()))
                .unwrap()
                .task
                .unwrap();
            let result = match task {
                Task::Amdgpu(options) => amdgpu::build(&root, options),
                _ => unreachable!(),
            };
            let error = result.unwrap_err();
            if args[0] == "amdgpu" && args.contains(&"--test") {
                assert!(error.to_string().starts_with("--test"), "{error:#}");
            }
            assert!(!root.exists(), "preflight started a build");
        }
        assert_eq!(
            Family::ALL.iter().map(|family| family.name()).collect::<Vec<_>>(),
            [
                "unary",
                "data",
                "nn",
                "optim",
                "reduce",
                "indexing",
                "conv",
                "binary",
                "ternary",
                "ggml",
                "transformer"
            ]
        );
        assert!(Family::all_for_build(true).eq(Family::ALL.iter().copied()));
        assert!(Family::all_for_build(false).eq(Family::ALL.iter().copied().filter(|&f| f != Family::Ggml)));
    }
}
