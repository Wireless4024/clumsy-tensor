//! GPU build orchestration, not another kernel crate or export declaration.
//! <https://doc.rust-lang.org/rustc/platform-support/nvptx64-nvidia-cuda.html>
//! <https://doc.rust-lang.org/cargo/reference/profiles.html>
//! <https://docs.rs/clap/latest/clap/_derive/_tutorial/index.html>
use anyhow::{
    Context,
    Result,
    ensure,
};
use clap::{
    Args,
    CommandFactory,
    Parser,
    Subcommand,
    ValueEnum,
};
use clumsy_kernels_artifact::{
    PtxHeader,
    cuda_config::{
        parse_ptx,
        parse_sm,
    },
};
use std::path::{
    Path,
    PathBuf,
};

mod amdgpu;
mod clean;
mod cross;
mod cuda;
mod dist;
mod features;
mod fixture;
mod math_constants;
mod nvptx_linker;
mod release_test;
mod spirv;
// Share private author-side mechanics without adding them to the artifact API.
#[path = "../../clumsy-kernels/artifact/src/toolchain/command.rs"]
mod toolchain;
use toolchain::{
    capture,
    tool,
};

const TARGET: &str = "nvptx64-nvidia-cuda";
const CUDA_HELP: &str = "Build Rust device libraries as PTX and cubin, rebuilding core/alloc for the selected
target. SM/PTX are required: no build-machine GPU detection or silent fallback.
NVPTX only: optimized code with source line information by default; --release strips it.
Host libraries, build scripts and proc macros retain their existing Cargo profiles.
--line-info keeps the source line information in a --release build.
Device debug assertions are off unless --debug-assertions is requested for Rust inputs.
Outputs: target/kernels/<family>/ or target/kernels/downstream/<name>/.
--sm accepts a comma-separated list, e.g. sm70:ptx70,sm89:ptx88,120.
Each target gets its own concurrent Cargo build; bare SMs use --ptx.
--distribution publishes one <module>.cuda.tar.zst with every requested cubin and
only the highest numeric SM's PTX, to target/kernels/distribution or --out-dir.
CLUMSY_CUDA_PORTABLE=1 requires --distribution and Rust inputs; it packages each
SM's PTX without running ptxas. Supply the archive directory as CLUMSY_KERNEL_BUNDLE.
Unary is the default only when no input is selected. Repeat --module NAME=PATH to add
kernel crates (directory or Cargo.toml) or existing .ptx files, optionally alongside --family.
Rust inputs use the native NVPTX scheduler wrapper unless --no-scheduler-overrides is set.
Existing PTX keeps its own ISA and debug information; --sm selects the cubin target.
In a mixed family/module build, Cargo features and panic messages apply to the family.
Existing kernel numerical/check policies are unchanged; existing PTX that declares a
debug target is assembled with ptxas -O0.
";

#[derive(Parser, Debug)]
#[command(
    name = "cargo xtask",
    about = "GPU artifact builds, cross builds, fixture preparation, release tests and build cleanup"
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
        /// Checkout containing tools/nvptx-linker.rs; defaults to this workspace.
        #[arg(long)]
        root: Option<PathBuf>,
        /// Also prepare NoAlias lowering and print its library path on a second line.
        #[arg(long)]
        noalias: bool,
    },
    /// Prepare reusable per-crate fixtures once; tests never generate them.
    Fixture,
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
    #[command(after_help = CUDA_HELP)]
    Cuda(Options),
    /// Build one or all native AMD families for an explicit gfx processor.
    Amdgpu(amdgpu::Options),
    /// Build the WGPU provider's shader entries (SPIR-V and WGSL) into the image store.
    Spirv(spirv::Options),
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

#[derive(Args, Clone, Debug, Eq, PartialEq)]
struct Options {
    /// Built-in kernel families, repeatable or comma-separated. Defaults to unary with no other input.
    #[arg(
        long,
        value_enum,
        value_delimiter = ',',
        default_value = "unary",
        default_value_if("all_families", clap::builder::ArgPredicate::Equals("true".into()), None),
        default_value_if("module", clap::builder::ArgPredicate::IsPresent, None)
    )]
    family: Vec<Family>,
    /// Build every built-in family (including GGML with --ggml).
    #[arg(long, conflicts_with = "family")]
    all_families: bool,
    /// Downstream kernel crate directory, Cargo.toml or PTX file; repeatable.
    #[arg(long, value_name = "NAME=PATH", value_parser = cuda::parse_module)]
    module: Vec<(String, PathBuf)>,
    /// Publish loader-shaped images and receipts to this directory, including selections.
    #[arg(long)]
    out_dir: Option<PathBuf>,
    /// Comma-separated GPU architectures with optional per-SM ISA, e.g. sm80:ptx70,sm89:ptx88,120.
    #[arg(long, value_name = "SM", value_parser = parse_sms)]
    sm: String,
    /// Publish one solid tar.zst per module with all cubins and the highest SM's PTX.
    #[arg(long)]
    distribution: bool,
    /// PTX ISA for SMs without an override, e.g. 8.7 or ptx87.
    #[arg(long, value_name = "PTX", value_parser = parse_ptx)]
    ptx: String,
    /// Strip device debug information unless --line-info is selected.
    #[arg(long, overrides_with = "release")]
    release: bool,
    /// Keep source line information in a --release build; other builds always keep it.
    #[arg(long, overrides_with = "line_info")]
    line_info: bool,
    /// Enable device debug assertions, independently of debug information and panic messages.
    #[arg(long)]
    debug_assertions: bool,
    /// Use the normal Cargo linker without Clumsy's LLVM scheduler overrides for Rust inputs.
    #[arg(long)]
    no_scheduler_overrides: bool,
    /// Lower NoAlias loads with the standard linker (requires matching LLVM 23 SDK).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    noalias: bool,
    /// Enable device panic messages and source locations.
    #[arg(long, overrides_with = "panic_messages")]
    panic_messages: bool,
    /// Include GGML format support (implicit for the ggml family; the nn family gains its `paged::q8` entries).
    #[arg(long)]
    ggml: bool,
    /// Additional kernel-family Cargo features, e.g. kernel-add,dtype-f64.
    #[arg(long, value_delimiter = ',')]
    features: Vec<String>,
}

impl Options {
    fn profile(&self) -> &'static str {
        if self.release { "release" } else { "dev" }
    }
    /// Source locations are the only debug information a build carries: full
    /// debug data makes ptxas refuse optimized assembly.
    fn locations(&self) -> bool {
        self.line_info || !self.release
    }
    fn debug(&self) -> &'static str {
        if self.locations() { "line-directives-only" } else { "0" }
    }
    fn strip(&self) -> &'static str {
        if self.locations() { "none" } else { "debuginfo" }
    }
    fn ptxas_flags(&self) -> &'static [&'static str] {
        if self.locations() {
            &["-O3", "--generate-line-info"]
        } else {
            &["-O3"]
        }
    }
    /// Whether this build stays out of the implicit image store. A feature
    /// selection would replace a complete image there. An architecture-suffixed
    /// target has no runtime form, and one such file makes a directory load
    /// fail, so it is published only where `--out-dir` asks.
    fn isolated(&self) -> bool {
        self.debug_assertions || self.features.iter().any(|f| f != "vendor-math") || self.sm.ends_with(['a', 'f'])
    }
    fn variant(&self, features: &[String]) -> String {
        let mut variant = self.profile().to_owned();
        // The dev profile always keeps locations, so only release names them.
        if self.release && self.line_info {
            variant.push_str("-line-info");
        }
        if self.debug_assertions {
            variant.push_str("-debug-assertions");
        }
        for feature in features {
            variant.push('-');
            variant.push_str(feature);
        }
        variant
    }
    fn flags(&self, panic_enabled: bool) -> Vec<String> {
        // An explicit target keeps these flags off host proc macros/build scripts.
        // Rebuilding core avoids mismatched target features and inherited debug data.
        let panic = if panic_enabled { "abort" } else { "immediate-abort" };
        clumsy_rustflags::TargetProfile::cuda(
            self.sm.parse().expect("validated SM"),
            self.ptx.parse().expect("validated PTX"),
        )
        .rustflags(&clumsy_rustflags::Codegen::Cuda {
            panic,
            debug_assertions: self.debug_assertions,
            debuginfo: Some(self.debug()),
            strip: Some(self.strip()),
            installed_core: false,
            ptx_features: None,
        })
        .to_string()
        .split('\x1f')
        .map(str::to_owned)
        .collect()
    }
    fn prepare_ptx(&self, text: String) -> String {
        if !self.locations() {
            return text;
        }
        // Unreferenced LLVM debug labels can inhibit ptxas optimizations.
        // Preserve source locations and every label used by code or debug data.
        let debug_label = |name: &str| {
            ["$L__tmp", "$L__func_begin", "$L__func_end"].iter().any(|prefix| {
                name.strip_prefix(*prefix)
                    .is_some_and(|suffix| !suffix.is_empty() && suffix.bytes().all(|c| c.is_ascii_digit()))
            })
        };
        let mut uses = std::collections::HashMap::new();
        for token in text.split(|c: char| !c.is_ascii_alphanumeric() && !matches!(c, '_' | '$' | '.')) {
            if debug_label(token) {
                *uses.entry(token).or_insert(0usize) += 1;
            }
        }
        text.split_inclusive('\n')
            .filter(|line| {
                !line
                    .trim()
                    .strip_suffix(':')
                    .is_some_and(|label| debug_label(label) && uses.get(label) == Some(&1))
            })
            .collect()
    }
}

fn parse_sms(value: &str) -> Result<String, String> {
    let mut targets = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for spec in value.split(',') {
        let (sm, ptx) = spec.split_once(':').map_or((spec, None), |(s, p)| (s, Some(p)));
        let target = parse_sm(sm.strip_prefix("sm_").or_else(|| sm.strip_prefix("sm")).unwrap_or(sm))
            .map_err(|error| error.to_string())?;
        if !seen.insert(target.clone()) {
            return Err(format!("duplicate SM {target}"));
        }
        targets.push(match ptx {
            Some(ptx) => format!("{target}:{}", parse_ptx(ptx).map_err(|e| e.to_string())?),
            None => target,
        });
    }
    Ok(targets.join(","))
}

fn advertised(text: &str, name: &str) -> bool {
    text.lines().any(|line| line.split_whitespace().next() == Some(name))
}
/// Fails unless the module declares the requested ISA level. The compiler
/// emits the highest level its flags leave enabled, without a diagnostic.
fn ensure_ptx_level(header: &PtxHeader, requested: &str) -> Result<()> {
    let version = header.version();
    ensure!(
        format!("ptx{version}") == requested,
        "compiler emitted PTX {}.{}, requested {requested}; no silent version upgrade",
        version / 10,
        version % 10
    );
    Ok(())
}
fn verify_ptx(text: &str, options: &Options) -> Result<usize> {
    let header = PtxHeader::parse(text).map_err(anyhow::Error::msg)?;
    ensure_ptx_level(&header, &options.ptx)?;
    ensure!(header.target() == options.sm, "PTX target differs from requested SM");
    ensure!(
        !header.debug() && !header.debug_info(),
        "PTX carries full debug data, which ptxas cannot assemble optimized"
    );
    if options.locations() {
        ensure!(header.locations(), "PTX is missing the requested source locations");
    } else {
        ensure!(!header.locations(), "release PTX retained source locations");
    }
    let entries = header.exported_entry_count();
    ensure!(entries != 0, "PTX contains no exported kernels");
    Ok(entries)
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
        Task::Test(options) => release_test::run(root, options),
        Task::Dist(options) => dist::run(root, options),
        Task::Clean(options) => clean::run(root, options),
        Task::MathConstants(options) => math_constants::run(root, options),
        Task::Features(options) => features::run(root, options),
        Task::Cross(options) => cross::run(root, options),
        Task::Amdgpu(options) => amdgpu::build(root, options),
        Task::Spirv(options) => spirv::build(root, options),
        Task::Cuda(options) => cuda::build(root, options),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
    pub(super) fn parse(args: &[&str]) -> Options {
        let Some(Task::Cuda(options)) = Cli::try_parse_from(std::iter::once("xtask").chain(args.iter().copied()))
            .unwrap()
            .task
        else {
            panic!("expected CUDA command");
        };
        options
    }
    #[test]
    fn profiles_and_target_selection_are_explicit() {
        let plain = parse(&["cuda", "--sm", "89", "--ptx", "8.7"]);
        assert!(plain.noalias);
        let ordinary = parse(&["cuda", "--sm", "89", "--ptx", "8.7", "--noalias=false"]);
        assert!(!ordinary.noalias);
        assert_eq!(plain.family, [Family::Unary]);
        assert_eq!(
            (&*plain.sm, &*plain.ptx, plain.debug(), plain.strip()),
            ("sm_89", "ptx87", "line-directives-only", "none")
        );
        assert_eq!(plain.ptxas_flags(), &["-O3", "--generate-line-info"]);
        let repeated = parse(&["cuda", "--sm", "89", "--ptx", "8.7", "--line-info"]);
        assert_eq!(
            (repeated.flags(false), repeated.variant(&[])),
            (plain.flags(false), plain.variant(&[]))
        );
        assert_eq!(plain.variant(&[]), "dev");
        let release = parse(&["cuda", "--sm", "sm_90a", "--ptx", "ptx87", "--release"]);
        assert_eq!((release.debug(), release.strip()), ("0", "debuginfo"));
        assert_eq!(release.ptxas_flags(), &["-O3"]);
        let lines = parse(&["cuda", "--sm", "89", "--ptx", "8.7", "--release", "--line-info"]);
        assert_eq!((lines.debug(), lines.strip()), ("line-directives-only", "none"));
        assert_eq!(lines.flags(false), plain.flags(false));
        assert_eq!(lines.ptxas_flags(), plain.ptxas_flags());
        assert_eq!(lines.variant(&[]), "release-line-info");
        assert!(!release.no_scheduler_overrides);
        assert!(release.isolated() && !plain.isolated());
        let vendor = parse(&["cuda", "--sm", "89", "--ptx", "8.7", "--features", "vendor-math"]);
        let selected = parse(&[
            "cuda",
            "--sm",
            "89",
            "--ptx",
            "8.7",
            "--features",
            "vendor-math,kernel-add",
        ]);
        assert!(!vendor.isolated() && selected.isolated());
        let stock = parse(&[
            "cuda",
            "--sm",
            "sm_90a",
            "--ptx",
            "ptx87",
            "--release",
            "--no-scheduler-overrides",
        ]);
        assert!(stock.no_scheduler_overrides);
        assert_eq!(release.flags(false), stock.flags(false));
        assert_eq!(release.ptxas_flags(), stock.ptxas_flags());
    }

    #[test]
    fn multi_target_lists_are_explicit_and_unique() {
        let cuda = parse(&["cuda", "--sm", "120,sm_80,89", "--ptx", "8.8", "--distribution"]);
        assert_eq!(cuda.sm, "sm_120,sm_80,sm_89");
        let mixed = parse(&["cuda", "--sm", "sm70:7.0,sm_89:ptx88,120", "--ptx", "8.7"]);
        assert_eq!(mixed.sm, "sm_70:ptx70,sm_89:ptx88,sm_120");
        assert!(cuda.distribution);
        assert!(Cli::try_parse_from(["xtask", "amdgpu", "--gfx", "gfx1036,gfx1201", "--distribution"]).is_ok());
        for args in [
            &["cuda", "--sm", "89,sm_89", "--ptx", "8.8"][..],
            &["cuda", "--sm", "89,", "--ptx", "8.8"],
            &["cuda", "--sm", "sm89:ptx88,89:ptx87", "--ptx", "8.8"],
            &["cuda", "--sm", "sm89:8.77", "--ptx", "8.8"],
            &["amdgpu", "--gfx", "gfx1201,gfx1201"],
            &["amdgpu", "--gfx", "gfx1036,"],
            &["amdgpu", "--gpu", "gfx1201"],
        ] {
            assert!(Cli::try_parse_from(std::iter::once("xtask").chain(args.iter().copied())).is_err());
        }
    }

    #[test]
    fn distribution_rejects_unsupported_inputs_before_compilation() {
        let root = std::env::temp_dir().join(format!("clumsy-distribution-preflight-{}", std::process::id()));
        assert!(!root.exists());
        let ptx =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../tools/downstream-kernel-example/kernels/write_value.ptx");
        #[cfg(unix)]
        let ptx = {
            let alias = root.with_extension("alias");
            std::os::unix::fs::symlink(ptx, &alias).unwrap();
            alias
        };
        let external = format!("external={}", ptx.display());
        for (args, expected) in [
            (
                &["cuda", "--sm", "89,90a", "--ptx", "8.8", "--distribution"][..],
                "numeric SM",
            ),
            (
                &[
                    "cuda",
                    "--sm",
                    "80,89",
                    "--ptx",
                    "8.8",
                    "--module",
                    &external,
                    "--distribution",
                ][..],
                "Rust kernel inputs",
            ),
            (
                &["cuda", "--sm", "89:ptx87", "--ptx", "8.8", "--module", &external],
                "per-SM PTX versions require Rust inputs",
            ),
            (
                &[
                    "cuda",
                    "--sm",
                    "89",
                    "--ptx",
                    "8.8",
                    "--features",
                    "kernel-add",
                    "--distribution",
                ][..],
                "require --out-dir",
            ),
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
            let task = Cli::try_parse_from(std::iter::once("xtask").chain(args.iter().copied()))
                .unwrap()
                .task
                .unwrap();
            let error = match task {
                Task::Cuda(options) => cuda::build(&root, options),
                Task::Amdgpu(options) => amdgpu::build(&root, options),
                _ => unreachable!(),
            }
            .unwrap_err();
            assert!(error.to_string().contains(expected), "{error:#}");
            assert!(!root.exists(), "preflight started a build");
        }
        #[cfg(unix)]
        std::fs::remove_file(ptx).unwrap();
    }

    #[test]
    fn device_assertions_are_explicit_and_independent_of_profile() {
        for profile in [&[][..], &["--release"][..], &["--release", "--line-info"][..]] {
            let mut args = vec!["cuda", "--sm", "89", "--ptx", "8.8"];
            args.extend(profile);
            let plain = parse(&args);
            args.push("--debug-assertions");
            let checked = parse(&args);
            assert!(!plain.debug_assertions && checked.debug_assertions);
            assert_eq!(
                checked.flags(false).join("\x1f"),
                plain
                    .flags(false)
                    .join("\x1f")
                    .replace("debug-assertions=off", "debug-assertions=on")
            );
            assert_eq!(checked.variant(&[]), format!("{}-debug-assertions", plain.variant(&[])));
            assert!(checked.isolated());
        }
    }
    #[test]
    fn malformed_options_do_not_start_compilation() {
        for args in [
            &["cuda"][..],
            &["cuda", "--sm", "89", "--ptx", "8.77"],
            &["cuda", "--sm", "89aa", "--ptx", "87"],
            &["cuda", "--sm", "89", "--sm", "80"],
            &["cuda", "--other"],
        ] {
            assert!(Cli::try_parse_from(std::iter::once("xtask").chain(args.iter().copied())).is_err());
        }
        assert!(!advertised("    sm_89\n    sm_90a", "sm_90"));
    }
    #[test]
    fn normalized_ptx_input_remains_parseable_for_codegen() {
        for ptx in ["0.8", "08", "ptx08"] {
            let options = parse(&["cuda", "--sm", "89", "--ptx", ptx]);
            assert!(options.flags(false).iter().any(|flag| flag == "target-feature=+ptx08"));
        }
    }

    #[test]
    fn emitted_metadata_is_checked_not_inferred_from_flags() {
        let options = parse(&["cuda", "--sm", "89", "--ptx", "8.7", "--release"]);
        let ptx = ".version 8.7\n.target sm_89\n.visible .entry test() {}";
        assert_eq!(verify_ptx(ptx, &options).unwrap(), 1);
        assert!(verify_ptx(&ptx.replace("8.7", "8.8"), &options).is_err());
        let located = format!("{ptx}\n.loc 1 2 3");
        assert!(verify_ptx(&located, &options).is_err());
        for mode in [
            &["cuda", "--sm", "89", "--ptx", "8.7"][..],
            &["cuda", "--sm", "89", "--ptx", "8.7", "--release", "--line-info"],
        ] {
            let options = parse(mode);
            assert_eq!(verify_ptx(&located, &options).unwrap(), 1);
            assert!(verify_ptx(ptx, &options).is_err());
            assert!(verify_ptx(&located.replace("sm_89", "sm_89, debug"), &options).is_err());
            assert!(verify_ptx(&format!("{located}\n.section .debug_info"), &options).is_err());
        }
    }

    #[test]
    fn emitted_metadata_uses_lexical_directives() {
        let options = parse(&["cuda", "--sm", "89", "--ptx", "8.7", "--release"]);
        for (source, count) in [
            (
                ".version 8.7 // ISA\n.target sm_89 // processor\n.visible /* export */\n.entry empty() {}",
                1,
            ),
            (
                ".version 8.7\n.target sm_89\n/*\n.loc 1 2 3\n.visible .entry decoy() {}\n*/\n\
                 .file 1 \".debug_info .loc .visible .entry quoted() {}\"\n\
                 .visible .entry first() {} .visible .entry second() {}",
                2,
            ),
        ] {
            assert_eq!(verify_ptx(source, &options).unwrap(), count, "{source}");
        }
        for source in [
            ".version 8.7\n.target sm_89, debug // full debug\n.visible .entry empty() {}",
            ".version 8.7\n.target sm_89\n/*\n.visible .entry decoy() {}\n*/\n.entry hidden() {}",
            ".version 8.7\n.target sm_89\n.visible .entry empty() {}\n.section .debug_info {}",
        ] {
            assert!(verify_ptx(source, &options).is_err(), "{source}");
        }
    }

    #[test]
    fn line_info_removes_only_unreferenced_debug_labels() {
        let locations = ".file 1 \"kernel.rs\"\n.loc 1 55 0\n";
        let retained = "$L__tmp1:\nbra $L__tmp1;\n$L__tmp2:\n.b64 $L__tmp2;\n$L__BB0_1:\n$L__tmp_named:\n";
        let ptx =
            format!("{locations}$L__func_begin0:\n$L__tmp0:\n{retained}$L__tmp3:\n.b64 $L__tmp30;\n$L__func_end0:\n");
        for mode in [
            &["cuda", "--sm", "89", "--ptx", "8.7"][..],
            &["cuda", "--sm", "89", "--ptx", "8.7", "--release", "--line-info"],
        ] {
            assert_eq!(
                parse(mode).prepare_ptx(ptx.clone()),
                format!("{locations}{retained}.b64 $L__tmp30;\n")
            );
        }
        let stripped = parse(&["cuda", "--sm", "89", "--ptx", "8.7", "--release"]);
        assert_eq!(stripped.prepare_ptx(ptx.clone()), ptx);
    }

    #[test]
    fn clap_help_and_validation_are_wired_to_the_real_command() {
        Cli::command().debug_assert();
        assert!(Cli::try_parse_from(["xtask"]).unwrap().task.is_none());
        for args in [&["--help"][..], &["help"], &["cuda", "--help"], &["help", "cuda"]] {
            let error = Cli::try_parse_from(std::iter::once("xtask").chain(args.iter().copied())).unwrap_err();
            assert_eq!(error.kind(), clap::error::ErrorKind::DisplayHelp);
        }
        for args in [
            &["cuda", "--sm", "89"][..],
            &["cuda", "--ptx", "8.7"],
            &["cuda", "--sm", "89", "--ptx", "8.7", "--ptx", "8.0"],
            &["cuda", "--sm", "", "--ptx", "8.7"],
            &["cuda", "--sm", "89", "--ptx", ""],
            &["unknown"],
            &["cuda", "--sm", "89", "--ptx", "8.7", "extra"],
        ] {
            assert!(Cli::try_parse_from(std::iter::once("xtask").chain(args.iter().copied())).is_err());
        }
    }

    #[test]
    fn feature_order_and_repeated_boolean_flags_preserve_artifact_paths() {
        let options = parse(&[
            "cuda",
            "--sm=89",
            "--ptx=8.7",
            "--panic-messages",
            "--release",
            "--release",
            "--line-info",
            "--line-info",
        ]);
        assert!(options.panic_messages);
        assert_eq!(
            options.variant(&["panic-messages".into()]),
            "release-line-info-panic-messages"
        );
        assert_eq!(
            options.flags(true),
            [
                "-C",
                "opt-level=3",
                "-C",
                "panic=abort",
                "-C",
                "codegen-units=1",
                "-C",
                "overflow-checks=off",
                "-C",
                "debug-assertions=off",
                "-C",
                "target-cpu=sm_89",
                "-C",
                "target-feature=+ptx87",
                "-C",
                "debuginfo=line-directives-only",
                "-C",
                "strip=none",
                "-Zunstable-options"
            ]
        );
        let default = parse(&["cuda", "--sm=89", "--ptx=8.7"]);
        assert!(default.flags(false).iter().any(|flag| flag == "panic=immediate-abort"));
        let feature = parse(&["cuda", "--sm=89", "--ptx=8.7", "--features=panic-messages"]);
        assert!(feature.flags(true).iter().any(|flag| flag == "panic=abort"));
    }

    #[test]
    fn family_selection_preserves_default_and_feature_variant() {
        let implicit = parse(&["cuda", "--sm=89", "--ptx=8.7"]);
        assert_eq!(implicit, parse(&["cuda", "--family=unary", "--sm=89", "--ptx=8.7"]));
        let selected = parse(&[
            "cuda",
            "--family=binary",
            "--sm=89",
            "--ptx=8.7",
            "--release",
            "--features=kernel-add,dtype-f64",
        ]);
        assert_eq!(selected.family, [Family::Binary]);
        assert_eq!(selected.variant(&selected.features), "release-kernel-add-dtype-f64");
    }

    #[test]
    fn unsupported_family_names_fail_before_building() {
        for family in ["unknown", "all", "../unary", ""] {
            assert!(Cli::try_parse_from(["xtask", "cuda", "--family", family, "--sm", "89", "--ptx", "8.7"]).is_err());
        }
    }

    #[test]
    fn downstream_inputs_are_explicit_and_repeatable() {
        let args = [
            "cuda",
            "--sm=89",
            "--ptx=8.8",
            "--module=a=/some path/Cargo.toml",
            "--module=b=/input.ptx",
        ];
        let options = parse(&args);
        assert!(options.family.is_empty());
        assert_eq!(
            options.module,
            [
                ("a".into(), "/some path/Cargo.toml".into()),
                ("b".into(), "/input.ptx".into())
            ]
        );
        let mut args = args.to_vec();
        args.push("--family=binary");
        assert_eq!(parse(&args).family, [Family::Binary]);
        for bad in ["../a=/input.ptx", "a=", "a", "=/input.ptx"] {
            assert!(Cli::try_parse_from(["xtask", "cuda", "--sm=89", "--ptx=8.8", "--module", bad]).is_err());
        }
    }
}
