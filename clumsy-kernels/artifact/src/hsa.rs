//! Explicit author-side Rust-to-HSA build, shared by the installed CLI and xtask.
//! No workspace layout, GPU, HIP runtime, or recursive build-script invocation.
//! <https://doc.rust-lang.org/rustc/platform-support/amdgcn-amd-amdhsa.html>
use crate::metadata::{
    ImageMetadata,
    ImagePolicy,
};
use crate::toolchain::{
    capture,
    tool,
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
use std::{
    fs,
    path::{
        Path,
        PathBuf,
    },
    process::Command,
};

const TARGET: &str = "amdgcn-amd-amdhsa";
use crate::native::PLUGIN_LLVM_MAJOR;
#[cfg(test)]
use crate::native::check_plugin_llvm;
const PLUGIN_PASS: &str = "clumsy-amdgpu";
/// Set with the plugin; see `clumsy-compute/build/atomic_ir.rs`.
const PLUGIN_CFG: &str = "clumsy_amdgpu_plugin";
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Plugin {
    Off,
    Require,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Wave {
    Auto,
    #[value(name = "32")]
    Wave32,
    #[value(name = "64")]
    Wave64,
}
impl Wave {
    fn lanes(self) -> Option<u32> {
        match self {
            Self::Auto => None,
            Self::Wave32 => Some(32),
            Self::Wave64 => Some(64),
        }
    }
}
fn wave_rustflags(lanes: u32) -> Result<[&'static str; 3]> {
    Ok(clumsy_rustflags::Wave::try_from(lanes)?.rustflags())
}

#[derive(Args, Debug, Clone)]
pub struct BuildHsa {
    /// Kernel package or workspace manifest. Device code must be no_std.
    #[arg(long, default_value = "Cargo.toml")]
    pub manifest_path: PathBuf,
    /// Package name, required when the manifest does not identify one package.
    #[arg(short = 'p', long)]
    pub package: Option<String>,
    /// Exact gfx processors separated by semicolons, commas or spaces. --gpu overrides the environment.
    #[arg(long,env="PYTORCH_ROCM_ARCH",value_parser=parse_gpus)]
    pub gpu: String,
    /// Native wave width and default cooperative extent. auto probes the selected compiler and GPU target.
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
    /// Module name in `<name>.<gfx>.hsaco`. Defaults to package image metadata, then the package name.
    #[arg(long)]
    pub name: Option<String>,
    /// Output directory relative to the invoking directory, not the Clumsy checkout.
    #[arg(long, default_value = "artifacts")]
    pub out_dir: PathBuf,
    /// Scratch directory for compiler outputs and logs (not final packaged images).
    #[arg(long)]
    pub target_dir: Option<PathBuf>,
    /// Select the same rustup toolchain for metadata, rustc and the device build.
    #[arg(long)]
    pub toolchain: Option<String>,
    /// Device-package features only; default features are always disabled.
    #[arg(long, value_delimiter = ',')]
    pub features: Vec<String>,
    #[arg(long)]
    pub locked: bool,
    #[arg(long)]
    pub offline: bool,
    /// LLVM-23 pass, required for AMD shared_memory! static declarations.
    /// require fails if the plugin cannot be used, and promises ALL atomics address
    /// device-local coarse-grained memory, not host-coherent or remote memory.
    #[arg(long,value_enum,default_value_t=Plugin::Off)]
    pub plugin: Plugin,
    /// Enable invocation-scoped NoAlias loads with the selected LLVM plugin.
    #[arg(long)]
    pub noalias: bool,
    /// Maximum workgroup size for unmarked entries; 0 leaves their compiler default.
    #[arg(long)]
    pub flat_work_group_size: Option<u32>,
    /// Private-array loop unroll threshold; 0 leaves the compiler default.
    #[arg(long)]
    pub unroll_threshold_private: Option<u32>,
}
impl BuildHsa {
    pub fn new(manifest: impl Into<PathBuf>, gpu: impl Into<String>) -> Self {
        Self {
            manifest_path: manifest.into(),
            package: None,
            gpu: gpu.into(),
            wave: Wave::Auto,
            opt_level: 3,
            line_info: false,
            debug_assertions: false,
            name: None,
            out_dir: "artifacts".into(),
            target_dir: None,
            toolchain: None,
            features: Vec::new(),
            locked: false,
            offline: false,
            plugin: Plugin::Off,
            noalias: false,
            flat_work_group_size: None,
            unroll_threshold_private: None,
        }
    }
    fn command(&self, name: &str, fallback: &str, directory: &Path) -> Command {
        let mut command = Command::new(tool(name, fallback));
        command.current_dir(directory);
        if let Some(toolchain) = &self.toolchain {
            command.env("RUSTUP_TOOLCHAIN", toolchain);
        }
        command
    }
    fn cargo(&self, directory: &Path) -> Command {
        let mut command = self.command("CARGO", "cargo", directory);
        // Explicitly enable artifact-manifest parsing even outside the checkout's
        // .cargo configuration. The AMD build itself is a direct target build.
        command.arg("-Zbindeps");
        command
    }
    fn resolution(&self, command: &mut Command) {
        if self.locked {
            command.arg("--locked");
        }
        if self.offline {
            command.arg("--offline");
        }
    }
}
pub struct BuiltHsa {
    pub package: String,
    pub name: String,
    pub path: PathBuf,
    pub receipt: PathBuf,
    pub directory: PathBuf,
    pub entries: usize,
}
// Probe the same compiler and codegen flags before adding a wave override or
// compiling Clumsy. Reading the code object needs neither core nor a GPU.
fn probe_wave(options: &BuildHsa, root: &Path, directory: &Path, flags: &[String]) -> Result<u32> {
    let source = directory.join("wave_probe.rs");
    let image = directory.join("wave_probe.hsaco");
    fs::write(&source, include_str!("hsa/wave_probe.rs"))?;
    let mut rustc = options.command("RUSTC", "rustc", root);
    rustc
        .args(["--edition=2024", "--crate-type=cdylib", "--target", TARGET])
        .args(flags)
        .arg(&source)
        .arg("-o")
        .arg(&image);
    capture(&mut rustc, directory, "wave-probe")?;
    crate::hsaco::wavefront_size(&fs::read(image)?).map_err(anyhow::Error::msg)
}
pub fn parse_gpu(value: &str) -> Result<String> {
    ensure!(
        value
            .strip_prefix("gfx")
            .is_some_and(|s| !s.is_empty() && s.bytes().all(|c| c.is_ascii_hexdigit())),
        "expected an AMD gfx processor"
    );
    Ok(value.to_owned())
}
/// Normalize a build target list without dropping unsupported target suffixes.
/// <https://github.com/pytorch/pytorch/blob/0849859f46843d5b076266b71f3ca4c3359522b8/torch/utils/cpp_extension.py>
pub fn parse_gpus(value: &str) -> Result<String> {
    let mut targets = Vec::new();
    for value in value
        .split(|c: char| c == ';' || c == ',' || c.is_ascii_whitespace())
        .filter(|v| !v.is_empty())
    {
        let gpu = parse_gpu(value)?;
        if !targets.contains(&gpu) {
            targets.push(gpu);
        }
    }
    ensure!(
        !targets.is_empty(),
        "--gpu or PYTORCH_ROCM_ARCH must name at least one gfx processor"
    );
    Ok(targets.join(";"))
}
/// Build every requested target; each complete image is published independently.
/// The single-target build used by xtask remains explicit and ignores environment lists.
pub fn build_many(options: &BuildHsa) -> Result<Vec<BuiltHsa>> {
    let targets = parse_gpus(&options.gpu)?;
    let multiple = targets.contains(';');
    targets
        .split(';')
        .map(|gpu| {
            let mut one = options.clone();
            one.gpu = gpu.to_owned();
            if multiple && let Some(directory) = &options.target_dir {
                one.target_dir = Some(directory.join(gpu));
            }
            build(&one)
        })
        .collect()
}
fn artifact(stdout: &[u8], package: &str, target: &str) -> Result<PathBuf> {
    let mut paths = Vec::new();
    for line in clumsy_simd::utf8::from_utf8_lossy(stdout).lines() {
        let Ok(record) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        if record["reason"] == "compiler-artifact"
            && record["package_id"] == package
            && record["target"]["name"] == target
            && let Some(files) = record["filenames"].as_array()
        {
            paths.extend(
                files
                    .iter()
                    .filter_map(|p| p.as_str())
                    .filter(|p| p.ends_with(".elf"))
                    .map(PathBuf::from),
            );
        }
    }
    ensure!(
        paths.len() == 1,
        "expected one Cargo AMD ELF for {target}, got {paths:?}"
    );
    Ok(paths.remove(0))
}
/// Build one package selected by metadata; no hardcoded library target name or
/// source-tree path. This function must run from an author-side tool, not build.rs.
pub fn build(options: &BuildHsa) -> Result<BuiltHsa> {
    Ok(prepare(options, &[], None)?.build()?.remove(0))
}

/// Raw author requests for one library in a shared Cargo build.
pub struct HsaRequest {
    pub package: String,
    pub name: Option<String>,
    pub features: Vec<String>,
}

struct HsaPlan {
    package: String,
    package_id: String,
    target: String,
    policy: ImagePolicy,
    features: Vec<String>,
    panic_enabled: bool,
    out_dir: PathBuf,
}

/// Validated package policies, resolved before creating build outputs or locks.
pub struct PreparedHsa {
    options: BuildHsa,
    manifest: PathBuf,
    directory: PathBuf,
    plans: Vec<HsaPlan>,
    default_policy: ImagePolicy,
    workspace: bool,
}
impl PreparedHsa {
    /// Choose working directories using the resolved module names and features.
    pub fn output_directories(&mut self, mut directory: impl FnMut(&str, &str, &[String]) -> PathBuf) {
        for plan in &mut self.plans {
            plan.out_dir = directory(&plan.package, &plan.policy.module, &plan.features);
        }
    }
    pub fn build(self) -> Result<Vec<BuiltHsa>> {
        compile(self)
    }
}

/// Resolve workspace libraries once, before the caller takes its build lock.
/// The frontend default applies only when neither CLI nor package specifies a bound.
pub fn prepare_libraries(
    options: &BuildHsa,
    requests: &[HsaRequest],
    default_bound: Option<u32>,
) -> Result<PreparedHsa> {
    ensure!(
        !requests.is_empty() && options.target_dir.is_some(),
        "a workspace build needs libraries and a shared target directory"
    );
    prepare(options, requests, default_bound)
}

fn prepare(options: &BuildHsa, requests: &[HsaRequest], default_bound: Option<u32>) -> Result<PreparedHsa> {
    ensure!(
        std::env::var_os("OUT_DIR").is_none(),
        "build-hsa must run before the host build, not recursively from build.rs"
    );
    parse_gpu(&options.gpu)?;
    ensure!(options.opt_level <= 3, "AMD device optimization level must be 0..=3");
    let default_policy = ImageMetadata::default().resolve(
        "dependencies",
        None,
        options.flat_work_group_size,
        options.unroll_threshold_private,
        default_bound,
        options.plugin != Plugin::Off,
    )?;
    let manifest = options
        .manifest_path
        .canonicalize()
        .context("resolve --manifest-path")?;
    let root = manifest.parent().context("manifest needs a parent")?;
    let mut metadata = options.cargo(root);
    metadata
        .args(["metadata", "--no-deps", "--format-version=1", "--manifest-path"])
        .arg(&manifest);
    options.resolution(&mut metadata);
    let output = metadata
        .output()
        .context("run cargo metadata (nightly Cargo and rust-src are required)")?;
    ensure!(
        output.status.success(),
        "cargo metadata failed: {}",
        clumsy_simd::utf8::from_utf8_lossy(&output.stderr)
    );
    let metadata: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    let packages = metadata["packages"]
        .as_array()
        .context("Cargo metadata has no packages")?;
    let members = metadata["workspace_members"]
        .as_array()
        .context("Cargo metadata has no workspace members")?;
    let selected: Vec<_> = packages
        .iter()
        .filter(|p| {
            members.contains(&p["id"])
                && if !requests.is_empty() {
                    requests.iter().any(|r| p["name"] == r.package)
                } else {
                    match &options.package {
                        Some(name) => p["name"] == *name,
                        None => p["manifest_path"].as_str() == manifest.to_str(),
                    }
                }
        })
        .collect();
    ensure!(
        selected.len() == requests.len().max(1),
        "expected one workspace member per requested kernel package; found {} candidates",
        selected.len()
    );
    let mut plans: Vec<HsaPlan> = Vec::new();
    for package in selected {
        let package_name = package["name"].as_str().context("package name")?;
        let package_id = package["id"].as_str().context("package id")?;
        let targets = package["targets"].as_array().context("package targets")?;
        let libs: Vec<_> = targets
            .iter()
            .filter(|t| {
                t["kind"]
                    .as_array()
                    .is_some_and(|k| k.iter().any(|v| matches!(v.as_str(), Some("lib" | "rlib" | "cdylib"))))
            })
            .collect();
        ensure!(libs.len() == 1, "kernel package must have exactly one library target");
        if requests.len() > 1 {
            ensure!(
                libs[0]["crate_types"]
                    .as_array()
                    .is_some_and(|t| t.iter().any(|v| v == "cdylib")),
                "{package_name} must declare a cdylib for a multi-package build"
            );
        }
        let target = libs[0]["name"].as_str().context("library target name")?;
        let request = requests.iter().find(|r| r.package == package_name);
        let author = ImageMetadata::from_package(package)?;
        let policy = author.resolve(
            package_name,
            request.and_then(|r| r.name.as_deref()).or(options.name.as_deref()),
            options.flat_work_group_size,
            options.unroll_threshold_private,
            default_bound,
            options.plugin != Plugin::Off,
        )?;
        ensure!(
            !plans.iter().any(|p| p.policy.module == policy.module),
            "duplicate image module {}",
            policy.module
        );
        let features = request.map_or(&options.features, |r| &r.features).clone();
        let panic_enabled = author.panic_enabled(package, &features);
        plans.push(HsaPlan {
            package: package_name.into(),
            package_id: package_id.into(),
            target: target.into(),
            policy,
            features,
            panic_enabled,
            out_dir: options.out_dir.clone(),
        });
    }
    let directory = options.target_dir.clone().unwrap_or_else(|| {
        PathBuf::from(metadata["target_directory"].as_str().unwrap())
            .join("clumsy-hsa")
            .join(&plans[0].package)
            .join(&options.gpu)
    });
    Ok(PreparedHsa {
        options: options.clone(),
        manifest,
        directory,
        plans,
        default_policy,
        workspace: !requests.is_empty(),
    })
}

/// The same leaf vector configures Cargo and describes each emitted image.
fn leaf_flags(plugin: Option<&Path>, policy: &ImagePolicy) -> Vec<String> {
    let mut flags = Vec::new();
    if let Some(path) = plugin {
        flags.push(format!("-Zllvm-plugins={}", path.display()));
        flags.push(match policy.flat_work_group_size {
            Some(n) => format!("-Cpasses={PLUGIN_PASS}<flat-work-group-size={n}>"),
            None => format!("-Cpasses={PLUGIN_PASS}"),
        });
    }
    if let Some(n) = policy.unroll_threshold_private {
        flags.push(format!("-Cllvm-args=-amdgpu-unroll-threshold-private={n}"));
    }
    flags
}

fn compile(prepared: PreparedHsa) -> Result<Vec<BuiltHsa>> {
    let PreparedHsa {
        options,
        manifest,
        directory,
        plans,
        default_policy,
        workspace,
    } = prepared;
    let options = &options;
    let root = manifest.parent().context("manifest needs a parent")?;
    fs::create_dir_all(&directory)?;
    let directory = directory.canonicalize()?;
    let mut rustc = options.command("RUSTC", "rustc", root);
    let cpus = capture(
        rustc.args(["--target", TARGET, "--print", "target-cpus"]),
        &directory,
        "target-cpus",
    )?;
    ensure!(
        clumsy_simd::utf8::from_utf8_lossy(&cpus.stdout)
            .lines()
            .any(|l| l.split_whitespace().next() == Some(&options.gpu)),
        "rustc does not advertise {}",
        options.gpu
    );
    let version = capture(options.command("RUSTC", "rustc", root).arg("-vV"), &directory, "rustc")?;
    let rustc_version = clumsy_simd::utf8::from_utf8_lossy(&version.stdout).into_owned();
    ensure!(
        rustc_version.contains("nightly") || rustc_version.contains("-dev"),
        "build-hsa requires nightly rustc with rust-src"
    );
    let (plugin, plugin_note) = pass_plugin(
        &directory,
        &rustc_version,
        options.plugin,
        &mut options.command("RUSTC", "rustc", root),
    )?;
    let panic = if plans.iter().any(|p| p.panic_enabled) {
        "abort"
    } else {
        "immediate-abort"
    };
    let mut flags: Vec<String> =
        clumsy_rustflags::TargetProfile::hip(clumsy_rustflags::Gfx::parse(&options.gpu)?, None)
            .rustflags(&clumsy_rustflags::Codegen::Hip {
                opt_level: u32::from(options.opt_level),
                panic,
                debug_assertions: options.debug_assertions,
                line_info: options.line_info,
            })
            .to_string()
            .split('\x1f')
            .map(str::to_owned)
            .collect();
    // The cfg is common so dependencies and build scripts see the plugin promise.
    if plugin.is_some() {
        flags.push(format!("--cfg={PLUGIN_CFG}"));
    }
    ensure!(
        !options.noalias || plugin.is_some(),
        "--noalias requires --plugin require"
    );
    if options.noalias {
        flags.push("--cfg=clumsy_noalias_plugin".to_owned());
    }
    let single = plans.len() == 1;
    let default_leaf = leaf_flags(plugin.as_deref(), &default_policy);
    let mut probe_flags = flags.clone();
    probe_flags.extend(if single {
        leaf_flags(plugin.as_deref(), &plans[0].policy)
    } else {
        default_leaf.clone()
    });
    let wave = match options.wave.lanes() {
        Some(lanes) => lanes,
        None => {
            probe_wave(options, root, &directory, &probe_flags).context("resolve --wave auto from compiler metadata")?
        }
    };
    flags.extend(wave_rustflags(wave)?.map(str::to_owned));
    flags.extend(
        clumsy_rustflags::HipLink::Image
            .rustflags()
            .iter()
            .copied()
            .map(str::to_owned),
    );
    eprintln!("AMD wave: {wave} ({:?}, {})", options.wave, options.gpu);
    eprintln!("{plugin_note}");
    let mut cargo = options.cargo(root);
    cargo.env_remove("CLUMSY_NATIVE_PLUGIN");
    if let Some(path) = &plugin {
        cargo.env("CLUMSY_NATIVE_PLUGIN", path);
    }
    // AMDGPU has no libc; provide compiler-generated memory calls through Rust's builtins.
    cargo
        .args([if single { "rustc" } else { "build" }, "--manifest-path"])
        .arg(&manifest)
        .args([
            "--lib",
            "--release",
            "--no-default-features",
            "--target",
            TARGET,
            "-Zbuild-std=core,alloc",
            "-Zbuild-std-features=compiler-builtins-mem",
            "--message-format=json",
            "--target-dir",
        ])
        .arg(directory.join("cargo"));
    options.resolution(&mut cargo);
    let mut compile_flags = flags.clone();
    if single {
        let plan = &plans[0];
        cargo.arg("-p").arg(&plan.package);
        for feature in &plan.features {
            cargo.arg("--features").arg(feature);
        }
        let ir = if workspace { &plan.out_dir } else { &directory };
        fs::create_dir_all(ir)?;
        cargo.args(["--crate-type=cdylib", "--"]).arg(format!(
            "--emit=llvm-ir={},link",
            std::path::absolute(ir)?
                .join(format!("{}.ll", plan.policy.module))
                .display()
        ));
        compile_flags.extend(leaf_flags(plugin.as_deref(), &plan.policy));
    } else {
        cargo.arg("-p").arg(crate::image_build::PACKAGE);
        // Package profile flags keep each leaf's bound and unroll policy while
        // compatible families share their compiled dependencies.
        let profile_flags = !default_leaf.is_empty()
            || plans
                .iter()
                .any(|p| !leaf_flags(plugin.as_deref(), &p.policy).is_empty());
        if profile_flags {
            cargo.arg("-Zprofile-rustflags").arg("--config").arg(format!(
                "profile.release.rustflags={}",
                serde_json::to_string(&default_leaf)?
            ));
        }
        for plan in &plans {
            let family = plan
                .package
                .strip_prefix("clumsy-kernels-")
                .context("expected a catalogue package")?;
            crate::image_build::select(&mut cargo, family, &plan.features);
            let leaf = leaf_flags(plugin.as_deref(), &plan.policy);
            if profile_flags && leaf != default_leaf {
                cargo.arg("--config").arg(format!(
                    "profile.release.package.{}.rustflags={}",
                    plan.package,
                    serde_json::to_string(&leaf)?
                ));
            }
        }
    }
    cargo
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_TARGET_AMDGCN_AMD_AMDHSA_RUSTFLAGS")
        .env("CARGO_ENCODED_RUSTFLAGS", compile_flags.join("\x1f"));
    let compiled = capture(&mut cargo, &directory, "cargo")?;
    plans.into_iter().map(|plan| {
    let HsaPlan {package: package_name, package_id, target, policy, features, out_dir, ..} = plan;
    let name = &policy.module;
    let vendor_math = features.iter().any(|feature| feature.rsplit('/').next() == Some("vendor-math"));
    let image = fs::read(artifact(&compiled.stdout, &package_id, &target)?)?;
    let (declared, entries) = crate::hsaco::entries(&image).map_err(anyhow::Error::msg)?;
    ensure!(
        crate::hsaco::gfx(&declared) == options.gpu,
        "emitted target {declared} differs from {}",
        options.gpu
    );
    ensure!(!entries.is_empty(), "HSA code object has no kernel entries");
    let emitted_wave = crate::hsaco::wavefront_size(&image).map_err(anyhow::Error::msg)?;
    ensure!(
        emitted_wave == wave,
        "emitted wave width {emitted_wave} differs from selected width {wave}"
    );
    let store = crate::ImageStore::new(std::path::absolute(&out_dir)?);
    let path = store.image_path(name, crate::Backend::Hip, &options.gpu).map_err(anyhow::Error::msg)?;
    let receipt = crate::ImageStore::receipt_path(&path);
    let mut flags = flags.clone();
    flags.extend(leaf_flags(plugin.as_deref(), &policy));
    let record = serde_json::json!({"manifest":manifest,"package":package_name,"library":target,"name":name,
        "target":TARGET,"gpu":options.gpu,"flags":flags,"features":features,"artifact":path,
        "bytes":image.len(),"entries":entries.len(),"rustc":rustc_version,"wavefront_size":wave,"vendor_math":vendor_math,
        "plugin":{"enabled":plugin.is_some(),"note":plugin_note,"flat_work_group_size":plugin.as_ref().and(policy.flat_work_group_size)},
        "unroll_threshold_private":policy.unroll_threshold_private});
    store.publish(name, crate::Backend::Hip, &options.gpu, &image, &serde_json::to_vec_pretty(&record)?)?;
    eprintln!(
        "HSA_BUILD_PASS {} entries, {} bytes: {}",
        entries.len(),
        image.len(),
        path.display()
    );
    Ok(BuiltHsa {
        package: package_name,
        name: policy.module,
        path,
        receipt,
        directory: if workspace { out_dir } else { directory.clone() },
        entries: entries.len(),
    })}).collect()
}

// An enabled plugin is a lowering dependency, never a best-effort optimization.
fn pass_plugin(
    directory: &Path,
    rustc_version: &str,
    mode: Plugin,
    _rustc: &mut Command,
) -> Result<(Option<PathBuf>, String)> {
    const FALLBACK: &str = "Global handles retain flat addressing, min/max/bitwise atomics use compare-swap loops and registers are budgeted for 1024-lane workgroups";
    if mode == Plugin::Off {
        return Ok((
            None,
            format!("AMD plugin: disabled; static shared_memory! declarations are unavailable; {FALLBACK}"),
        ));
    }
    let source = format!(
        "{}\n{}",
        crate::native::READ_ONLY_INPUTS,
        include_str!("hsa/amdgpu.cpp")
    );
    let path = crate::native::prepare(directory, rustc_version, _rustc, &source, "clumsy_amdgpu")
        .context("build required AMD plugin")?;
    Ok((
        Some(path),
        format!(
            "AMD plugin: host LLVM {PLUGIN_LLVM_MAJOR} matches rustc; global pointers and static shared memory lowered; atomics marked coarse-grained device memory"
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wave_selection_pairs_native_mode_and_compute_extent() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            build: BuildHsa,
        }
        let default = Cli::try_parse_from(["build", "--gpu", "gfx1201"]).unwrap().build;
        assert_eq!(default.opt_level, 3);
        assert_eq!(default.opt_level, BuildHsa::new("Cargo.toml", "gfx1201").opt_level);
        assert_eq!(
            Cli::try_parse_from(["build", "--gpu", "gfx1201", "--opt-level", "2"])
                .unwrap()
                .build
                .opt_level,
            2
        );
        assert!(Cli::try_parse_from(["build", "--gpu", "gfx1201", "--opt-level", "4"]).is_err());
        assert!(!default.line_info);
        assert!(!default.debug_assertions);
        assert_eq!(
            default.debug_assertions,
            BuildHsa::new("Cargo.toml", "gfx1201").debug_assertions
        );
        assert!(
            Cli::try_parse_from(["build", "--gpu", "gfx1201", "--debug-assertions"])
                .unwrap()
                .build
                .debug_assertions
        );
        assert_eq!(default.line_info, BuildHsa::new("Cargo.toml", "gfx1201").line_info);
        assert!(
            Cli::try_parse_from(["build", "--gpu", "gfx1201", "--line-info"])
                .unwrap()
                .build
                .line_info
        );
        assert_eq!(default.wave, Wave::Auto);
        assert_eq!(default.wave, BuildHsa::new("Cargo.toml", "gfx1201").wave);
        assert_eq!(default.wave.lanes(), None);
        assert_eq!(
            Cli::try_parse_from(["build", "--gpu", "gfx1201", "--wave", "auto"])
                .unwrap()
                .build
                .wave,
            Wave::Auto
        );
        assert_eq!(default.plugin, Plugin::Off);
        assert_eq!(default.plugin, BuildHsa::new("Cargo.toml", "gfx1201").plugin);
        assert_eq!(
            Cli::try_parse_from(["build", "--gpu", "gfx1201", "--plugin", "require"])
                .unwrap()
                .build
                .plugin,
            Plugin::Require
        );
        assert!(Cli::try_parse_from(["build", "--gpu", "gfx1201", "--plugin", "auto"]).is_err());
        for (arg, wave, lanes, features, cfg) in [
            (
                "32",
                Wave::Wave32,
                32,
                "+wavefrontsize32,-wavefrontsize64",
                "--cfg=clumsy_amdgpu_wave=\"32\"",
            ),
            (
                "64",
                Wave::Wave64,
                64,
                "-wavefrontsize32,+wavefrontsize64",
                "--cfg=clumsy_amdgpu_wave=\"64\"",
            ),
        ] {
            let explicit = Cli::try_parse_from(["build", "--gpu", "gfx1201", "--wave", arg])
                .unwrap()
                .build;
            assert_eq!(explicit.wave, wave);
            assert_eq!(explicit.wave.lanes(), Some(lanes));
            assert_eq!(
                wave_rustflags(lanes).unwrap(),
                [
                    format!("-Ctarget-feature={features}"),
                    cfg.to_owned(),
                    format!("-Clink-arg=-plugin-opt=-mattr={features}")
                ]
            );
        }
        assert!(wave_rustflags(16).is_err());
        assert!(Cli::try_parse_from(["build", "--gpu", "gfx1201", "--wave", "16"]).is_err());
    }
    #[test]
    fn package_leaf_flags_preserve_bounds_and_unroll_when_the_plugin_is_off() {
        let author = ImageMetadata {
            flat_work_group_size: Some(1024),
            unroll_threshold_private: Some(300),
            ..Default::default()
        };
        let resolve = |bound, unroll, plugin| {
            author
                .resolve("reduce", None, bound, unroll, Some(256), plugin)
                .unwrap()
        };
        let plugin = Some(Path::new("pass.so"));
        assert_eq!(
            leaf_flags(plugin, &resolve(None, None, true)),
            [
                "-Zllvm-plugins=pass.so",
                "-Cpasses=clumsy-amdgpu<flat-work-group-size=1024>",
                "-Cllvm-args=-amdgpu-unroll-threshold-private=300"
            ]
        );
        assert_eq!(
            leaf_flags(plugin, &resolve(Some(256), Some(0), true)),
            [
                "-Zllvm-plugins=pass.so",
                "-Cpasses=clumsy-amdgpu<flat-work-group-size=256>"
            ]
        );
        assert_eq!(
            leaf_flags(plugin, &resolve(Some(0), Some(0), true)),
            ["-Zllvm-plugins=pass.so", "-Cpasses=clumsy-amdgpu"]
        );
        assert_eq!(
            leaf_flags(None, &resolve(None, None, false)),
            ["-Cllvm-args=-amdgpu-unroll-threshold-private=300"]
        );
    }
    #[test]
    fn targets_names_and_cargo_artifacts_are_checked() {
        for text in ["", "gfx", "gfx1201/other", "sm_89"] {
            assert!(parse_gpu(text).is_err());
        }
        assert_eq!(parse_gpu("gfx90a").unwrap(), "gfx90a");
        for text in ["", "..", "a/b", "a\\b"] {
            assert!(crate::validate_module_name(text).is_err());
        }
        let line=br#"{"reason":"compiler-artifact","package_id":"pkg","target":{"name":"custom_lib"},"filenames":["one.elf","one.rlib"]}"#;
        assert_eq!(artifact(line, "pkg", "custom_lib").unwrap(), PathBuf::from("one.elf"));
        assert!(artifact(line, "other", "custom_lib").is_err());
        assert!(artifact(&[line.as_slice(), b"\n", line.as_slice()].concat(), "pkg", "custom_lib").is_err());
    }
    #[test]
    fn target_lists_are_complete_and_never_silently_truncated() {
        assert_eq!(
            parse_gpus("gfx1201;gfx1036 gfx1201,gfx90a").unwrap(),
            "gfx1201;gfx1036;gfx90a"
        );
        for invalid in ["", " ; , ", "gfx1201;sm_89", "gfx1201:xnack+", "gfx1201;../gfx1036"] {
            assert!(parse_gpus(invalid).is_err());
        }
    }
    #[test]
    fn plugin_requires_a_compatible_llvm() {
        check_plugin_llvm(Some(23), Some(23)).unwrap();
        for (rustc, host, reason) in [
            (
                Some(24),
                Some(24),
                "rustc uses LLVM 24 but the plugin ABI is written for LLVM 23",
            ),
            (
                Some(22),
                Some(23),
                "rustc uses LLVM 22 but the plugin ABI is written for LLVM 23",
            ),
            (Some(23), Some(22), "host LLVM 22 differs from rustc's LLVM 23"),
            (None, Some(23), "rustc did not report its LLVM version"),
            (Some(23), None, "no usable llvm-config"),
        ] {
            assert!(check_plugin_llvm(rustc, host).unwrap_err().to_string().contains(reason));
        }
        // Explicit opt-out remains usable by plugin-free, launch-sized LDS kernels.
        assert!(
            pass_plugin(Path::new("unused"), "", Plugin::Off, &mut Command::new("unused"))
                .unwrap()
                .0
                .is_none()
        );
    }
    fn test_plugin(name: &str) -> (PathBuf, PathBuf) {
        let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(name);
        fs::create_dir_all(&directory).unwrap();
        let version = capture(Command::new(tool("RUSTC", "rustc")).arg("-vV"), &directory, "rustc").unwrap();
        let (plugin, _) = pass_plugin(
            &directory,
            &clumsy_simd::utf8::from_utf8_owned(version.stdout).unwrap(),
            Plugin::Require,
            &mut Command::new(tool("RUSTC", "rustc")),
        )
        .unwrap();
        (directory, plugin.unwrap())
    }
    #[test]
    #[ignore = "requires LLVM 23 development tools and clang++; no GPU execution"]
    fn launch_bounds_only_override_the_marked_entry() {
        let (directory, plugin) = test_plugin("amdgpu-bounds-pass-test");
        let source = directory.join("bounds.ll");
        let run = |entry: &str| {
            fs::write(
                &source,
                format!("target triple = \"amdgcn-amd-amdhsa\"\n{entry}\ndefine amdgpu_kernel void @control() \"amdgpu-flat-work-group-size\"=\"1,1024\" {{ ret void }}"),
            )
            .unwrap();
            Command::new(tool("OPT", "opt-23"))
                .arg("-load-pass-plugin")
                .arg(&plugin)
                .args(["-S", "-passes=clumsy-amdgpu<flat-work-group-size=512>", "-o", "-"])
                .arg(&source)
                .output()
                .unwrap()
        };
        let marker = r#"call void asm sideeffect "// LAUNCH_BOUNDS: max_threads=256 min_blocks=2", ""()"#;
        let entry = format!(
            "define amdgpu_kernel void @marked() \"target-cpu\"=\"gfx1201\" \"target-features\"=\"+wavefrontsize32,-wavefrontsize64\" {{\n{marker}\nret void }}"
        );
        let result = run(&entry);
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        let ir = String::from_utf8(result.stdout).unwrap();
        assert!(!ir.contains("LAUNCH_BOUNDS"));
        let attrs = |name: &str| {
            let header = ir.lines().find(|line| line.contains(name)).unwrap();
            let id = header.split("() ").nth(1).unwrap().split_whitespace().next().unwrap();
            ir.lines()
                .find(|line| line.starts_with(&format!("attributes {id} =")))
                .unwrap()
        };
        assert!(attrs("@marked()").contains("\"amdgpu-flat-work-group-size\"=\"1,256\""));
        assert!(attrs("@marked()").contains("\"amdgpu-waves-per-eu\"=\"4\""));
        assert!(attrs("@control()").contains("\"amdgpu-flat-work-group-size\"=\"1,512\""));
        assert!(!attrs("@control()").contains("waves-per-eu"));
        for (case, waves) in [
            (entry.replace("min_blocks=2", "min_blocks=4"), 8),
            (
                entry.replace("+wavefrontsize32,-wavefrontsize64", "-wavefrontsize32,+wavefrontsize64"),
                2,
            ),
            (entry.replace("+wavefrontsize32", "+cumode,+wavefrontsize32"), 8),
            (
                entry
                    .replace("max_threads=256", "max_threads=65")
                    .replace("min_blocks=2", "min_blocks=3"),
                3,
            ),
        ] {
            let result = run(&case);
            assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
            assert!(String::from_utf8_lossy(&result.stdout).contains(&format!("\"amdgpu-waves-per-eu\"=\"{waves}\"")));
        }
        let size_only = run(&entry.replace(" min_blocks=2", ""));
        assert!(size_only.status.success());
        let ir = String::from_utf8(size_only.stdout).unwrap();
        assert!(ir.contains("\"amdgpu-flat-work-group-size\"=\"1,256\"") && !ir.contains("waves-per-eu"));
        for invalid in [
            entry.replace("max_threads=256", "max_threads=0"),
            entry.replace("min_blocks", "minnctapersm"),
            entry.replace("amdgpu_kernel ", ""),
            entry.replace(marker, &format!("{marker}\n{marker}")),
        ] {
            let result = run(&invalid);
            assert!(!result.status.success() && String::from_utf8_lossy(&result.stderr).contains("LAUNCH_BOUNDS"));
        }
    }
    #[test]
    #[ignore = "requires LLVM 23 development tools and clang++; no GPU execution"]
    fn global_pointer_annotation_preserves_address_space() {
        let (directory, plugin) = test_plugin("amdgpu-global-pass-test");
        let source = directory.join("global.ll");
        fs::write(
            &source,
            r#"target triple = "amdgcn-amd-amdhsa"
@tag = private constant [14 x i8] c"clumsy.global\00"
@file = private constant [1 x i8] zeroinitializer
declare ptr @llvm.ptr.annotation.p0.p0(ptr, ptr, ptr, i32, ptr)
define i32 @global_atomic(ptr %p, i32 %value) {
  %g = call ptr @llvm.ptr.annotation.p0.p0(ptr %p, ptr @tag, ptr @file, i32 0, ptr null)
  %old = atomicrmw add ptr %g, i32 %value monotonic
  ret i32 %old
}
define i32 @raw_load(ptr %p) {
  %value = load i32, ptr %p, align 4
  ret i32 %value
}
"#,
        )
        .unwrap();
        for enabled in [false, true] {
            let mut opt = Command::new(tool("OPT", "opt-23"));
            if enabled {
                opt.arg("-load-pass-plugin").arg(&plugin);
            }
            opt.args(["-S", "-mcpu=gfx1201"])
                .arg(if enabled {
                    "-passes=default<O3>,clumsy-amdgpu"
                } else {
                    "-passes=default<O3>"
                })
                .arg(&source);
            let result = capture(&mut opt, &directory, if enabled { "enabled" } else { "disabled" }).unwrap();
            let ir = clumsy_simd::utf8::from_utf8_owned(result.stdout).unwrap();
            assert_eq!(ir.contains("atomicrmw add ptr addrspace(1)"), enabled, "{ir}");
            for metadata in ["!amdgpu.no.fine.grained.memory", "!amdgpu.no.remote.memory"] {
                assert_eq!(ir.contains(metadata), enabled, "{ir}");
            }
            let raw = ir
                .split("define i32 @raw_load")
                .nth(1)
                .unwrap()
                .split('}')
                .next()
                .unwrap();
            assert!(!raw.contains("addrspace(1)"), "{raw}");
        }
    }
}
