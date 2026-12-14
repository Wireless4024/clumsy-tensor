//! Native inference releases. Cargo's artifact messages select the executable
//! and source-backed notices; workspace metadata alone overstates enabled features.
use crate::{
    Family,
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
use clumsy_kernels_artifact::PtxHeader;
use serde_json::{
    Value,
    json,
};
use std::{
    collections::{
        BTreeMap,
        BTreeSet,
    },
    fs,
    path::{
        Path,
        PathBuf,
    },
    process::Command,
    time::{
        SystemTime,
        UNIX_EPOCH,
    },
};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Package {
    Inference,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, ValueEnum)]
enum Backend {
    Cuda,
    Hip,
}
impl Backend {
    fn name(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Hip => "hip",
        }
    }
}

#[derive(Args, Debug)]
pub struct Options {
    #[arg(value_enum)]
    package: Package,
    /// Require x86-64-v4 (AVX-512) instead of the default x86-64-v3.
    #[arg(long)]
    avx512: bool,
    /// Omit GPU backends from the release.
    #[arg(long, conflicts_with = "features")]
    cpu_only: bool,
    /// GPU backends whose device images will be built and embedded.
    #[arg(long, value_enum, value_delimiter = ',', default_value = "cuda,hip")]
    features: Vec<Backend>,
    /// NVIDIA SM for both the PTX baseline and embedded cubins.
    #[arg(long, default_value = "89")]
    cuda_sm: u32,
    /// PTX ISA accepted by the selected compiler and CUDA toolkit.
    #[arg(long, default_value = "8.8", value_parser = clumsy_kernels_artifact::cuda_config::parse_ptx)]
    cuda_ptx: String,
    /// Exact AMD processor to build and embed.
    #[arg(long, default_value = "gfx1201", value_parser = clumsy_kernels_artifact::hsa::parse_gpu)]
    hip_gfx: String,
    /// Complete notices for the CUDA toolkit used by the archive builder.
    #[arg(long)]
    cuda_notices: Option<PathBuf>,
    /// Complete notices for the ROCm device libraries used by the archive builder.
    #[arg(long)]
    rocm_notices: Option<PathBuf>,
    /// Limit concurrent Cargo compilation jobs.
    #[arg(short = 'j', long)]
    jobs: Option<u16>,
}
impl Options {
    fn cpu(&self) -> &'static str {
        if self.avx512 { "x86-64-v4" } else { "x86-64-v3" }
    }
    fn backends(&self) -> Vec<&'static str> {
        if self.cpu_only {
            return Vec::new();
        }
        let mut features = self.features.clone();
        features.sort();
        features.dedup();
        features.into_iter().map(Backend::name).collect()
    }
    fn features(&self) -> Vec<&'static str> {
        let backends = self.backends();
        let mut features = vec!["hf-hub", "logforth"];
        if !backends.is_empty() {
            features.push("built-in");
        }
        if backends.contains(&"cuda") {
            features.push("bundle");
        }
        features.extend(backends);
        features
    }
}

fn text(output: &[u8]) -> Result<&str> {
    Ok(clumsy_simd::utf8::from_utf8(output)?.trim())
}

/// Cargo builds local packages from the working tree, which can also contain
/// downloaded weights and generated fixtures. Use the index for membership and
/// the working tree for contents, including for vendored path dependencies.
struct Checkout {
    root: PathBuf,
    tracked: BTreeSet<PathBuf>,
}

impl Checkout {
    fn read(root: &Path) -> Result<Self> {
        let root = root.canonicalize()?;
        let files = Command::new("git")
            .current_dir(&root)
            .args(["ls-files", "--cached", "-z"])
            .output()
            .context("list tracked distribution sources")?;
        ensure!(files.status.success(), "git ls-files failed: {}", text(&files.stderr)?);
        let tracked = clumsy_simd::utf8::from_utf8(&files.stdout)?
            .split_terminator('\0')
            .map(|name| root.join(name))
            .collect();
        Ok(Self { root, tracked })
    }

    /// Flatten license links, but never use a tracked link to import an
    /// untracked file or an entire directory.
    fn copy_file(&self, source: &Path, destination: &Path) -> Result<()> {
        let target = source
            .canonicalize()
            .with_context(|| format!("resolve {}", source.display()))?;
        ensure!(
            self.tracked.contains(&target) && target.is_file(),
            "distribution source must resolve to a tracked file: {}",
            source.display()
        );
        copy_sources(&target, destination)
    }

    fn copy_package(&self, source: &Path, destination: &Path) -> Result<()> {
        ensure!(
            self.tracked.contains(&source.join("Cargo.toml")),
            "local package is not tracked in this checkout: {}",
            source.display()
        );
        for file in &self.tracked {
            if let Ok(relative) = file.strip_prefix(source) {
                self.copy_file(file, &destination.join(relative))?;
            }
        }
        Ok(())
    }
}

/// Keep complete external package and toolchain notice trees, including
/// source headers and nested notices. Never walk a directory symlink.
fn copy_sources(source: &Path, destination: &Path) -> Result<()> {
    if source.is_file() {
        fs::create_dir_all(destination.parent().context("source destination has no parent")?)?;
        fs::copy(source, destination).with_context(|| format!("copy {}", source.display()))?;
    } else {
        ensure!(
            !fs::symlink_metadata(source)?.file_type().is_symlink(),
            "directory symlink needs an explicit source-package decision: {}",
            source.display()
        );
        fs::create_dir_all(destination)?;
        for entry in fs::read_dir(source)? {
            let entry = entry?;
            if entry.file_name() == "target" || entry.file_name() == ".git" {
                continue;
            }
            copy_sources(&entry.path(), &destination.join(entry.file_name()))?;
        }
    }
    Ok(())
}

fn has_license(directory: &Path) -> Result<bool> {
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
        if entry.path().is_file() && ["license", "licence", "copying"].iter().any(|part| name.contains(part)) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn retain_package(checkout: &Checkout, package: &Value, destination: &Path, supplements: &Value) -> Result<()> {
    let source = Path::new(package["manifest_path"].as_str().context("package manifest missing")?)
        .parent()
        .context("package directory missing")?;
    let license = package["license_file"].as_str().map(|file| source.join(file));
    if package["source"].is_null() {
        checkout.copy_package(source, destination)?;
        if let Some(file) = license {
            checkout.copy_file(&file, &destination.join("LICENSE-declared"))?;
        }
    } else {
        copy_sources(source, destination)?;
        if let Some(file) = license {
            fs::copy(file, destination.join("LICENSE-declared"))?;
        }
    }
    if !has_license(destination)? {
        let name = package["name"].as_str().context("package name missing")?;
        let version = package["version"].as_str().context("package version missing")?;
        let supplement = supplements
            .as_array()
            .context("invalid license supplements")?
            .iter()
            .find(|item| item["packages"][name] == version)
            .with_context(|| {
                format!("{name} {version} has no packaged license text; inspect its pinned upstream before release")
            })?;
        let vcs: Value = serde_json::from_slice(&fs::read(source.join(".cargo_vcs_info.json"))?)?;
        ensure!(
            vcs["git"]["sha1"] == supplement["revision"],
            "license supplement revision changed for {name}"
        );
        // These exact upstream texts were checked against the canonical Apache
        // text, differing only in whitespace. Profiling permits this OR choice.
        checkout.copy_file(
            &checkout.root.join("LICENSE-APACHE"),
            &destination.join("LICENSE-APACHE"),
        )?;
        fs::write(
            destination.join("UPSTREAM-LICENSE.json"),
            serde_json::to_vec_pretty(supplement)?,
        )?;
    }
    ensure!(
        has_license(destination)?,
        "missing license text for {}",
        package["name"]
    );
    Ok(())
}

fn retain_device_notices(bundle: &Path, inputs: &[(&str, &Path)]) -> Result<Value> {
    fs::create_dir_all(bundle.join("licenses"))?;
    let mut notices = Vec::new();
    for (backend, source) in inputs {
        let relative = format!("licenses/{backend}-device-libraries.txt");
        fs::copy(source, bundle.join(&relative))?;
        notices.push(json!([backend, relative]));
    }
    Ok(Value::Array(notices))
}

struct Artifacts {
    executable: PathBuf,
    /// Features Cargo compiled each package with.
    packages: BTreeMap<String, BTreeSet<String>>,
    /// PTX modules the build emitted for the embedded device families.
    ptx: Vec<PathBuf>,
}
fn artifacts(stdout: &[u8], binary: &str) -> Result<Artifacts> {
    let mut executable = None;
    let mut packages: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut ptx = Vec::new();
    for line in clumsy_simd::utf8::from_utf8(stdout)?.lines() {
        let record: Value = serde_json::from_str(line)?;
        if record["reason"] != "compiler-artifact" {
            continue;
        }
        let id = record["package_id"].as_str().context("artifact package missing")?;
        let features = packages.entry(id.to_owned()).or_default();
        for feature in record["features"].as_array().context("artifact features missing")? {
            features.insert(feature.as_str().context("invalid artifact feature")?.to_owned());
        }
        for file in record["filenames"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            if file.ends_with(".ptx") {
                ptx.push(PathBuf::from(file));
            }
        }
        if record["target"]["name"] == binary
            && !record["profile"]["test"].as_bool().unwrap_or(false)
            && let Some(path) = record["executable"].as_str()
        {
            ensure!(executable.is_none(), "multiple executables for {binary}");
            executable = Some(PathBuf::from(path));
        }
    }
    Ok(Artifacts {
        executable: executable.context("Cargo did not report the release executable")?,
        packages,
        ptx,
    })
}

/// The `target-feature` value that leaves `requested` as the PTX level. Cargo
/// appends the per-target variable to the configuration file's device flags,
/// and the compiler emits the highest level left enabled, so every higher
/// level it advertises is turned off by name.
fn ptx_final_state(advertised: &str, requested: &str) -> Result<String> {
    let level = |name: &str| name.strip_prefix("ptx")?.parse::<u32>().ok();
    let wanted = level(requested).with_context(|| format!("{requested} is not a PTX level"))?;
    let mut state: Vec<String> = advertised
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .filter(|name| level(name).is_some_and(|other| other > wanted))
        .map(|name| format!("-{name}"))
        .collect();
    state.push(format!("+{requested}"));
    Ok(state.join(","))
}

// The ordinary builders own compilation and validation. A release selects only
// its requested images, never unrelated architectures left in the workspace image store.
fn device_images(root: &Path, options: &Options, directory: &Path, cargo: &mut Command) -> Result<()> {
    let backends = options.backends();
    if backends.is_empty() {
        return Ok(());
    }
    let xtask = std::env::current_exe()?;
    let images = directory.join("kernels");
    fs::create_dir(&images)?;
    cargo.env("CLUMSY_KERNEL_BUNDLE", &images);
    for family in Family::ALL {
        cargo.env_remove(format!("CLUMSY_AMDGPU_{}", family.name().to_ascii_uppercase()));
    }
    if backends.contains(&"cuda") {
        let advertised = capture(
            Command::new(tool("RUSTC", "rustc")).current_dir(root).args([
                "--target",
                clumsy_kernels_artifact::cuda::TARGET,
                "--print",
                "target-features",
            ]),
            directory,
            "nvptx-target-features",
        )?;
        let ptx_features = ptx_final_state(text(&advertised.stdout)?, &options.cuda_ptx)?;
        let profile = clumsy_rustflags::TargetProfile::cuda(
            clumsy_rustflags::Sm {
                number: options.cuda_sm,
                suffix: None,
            },
            options.cuda_ptx.parse()?,
        );
        let flags = profile
            .rustflags(&clumsy_rustflags::Codegen::Cuda {
                panic: "abort",
                debug_assertions: false,
                debuginfo: None,
                strip: None,
                installed_core: true,
                ptx_features: Some(&ptx_features),
            })
            .to_string();
        cargo
            .env("CLUMSY_BUNDLE_SMS", options.cuda_sm.to_string())
            .env("CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS", flags.replace('\x1f', " "));
    }
    if backends.contains(&"hip") {
        capture(
            Command::new(&xtask)
                .current_dir(root)
                .arg("amdgpu")
                .arg("--out-dir")
                .arg(&images)
                .args(["--all-families", "--clean", "--gfx", &options.hip_gfx]),
            directory,
            "hip-images",
        )?;
    }
    Ok(())
}

pub fn run(root: &Path, options: Options) -> Result<()> {
    ensure!(options.jobs != Some(0), "--jobs must be positive");
    let package = match options.package {
        Package::Inference => "clumsy-inference",
    };
    let backends = options.backends();
    let features = options.features();
    let mut device_notices = Vec::new();
    for (backend, option, path) in [
        ("cuda", "--cuda-notices", &options.cuda_notices),
        ("hip", "--rocm-notices", &options.rocm_notices),
    ] {
        if backends.contains(&backend) {
            let path = path
                .as_deref()
                .with_context(|| format!("{backend} archives require {option}"))?;
            ensure!(
                path.is_file(),
                "{option} must name a complete SDK notice file: {}",
                path.display()
            );
            device_notices.push((backend, path));
        }
    }
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let directory = root.join("target/dist").join(format!("{stamp}-{}", std::process::id()));
    fs::create_dir_all(&directory)?;
    println!("Release logs: {}", directory.display());
    let rustc = tool("RUSTC", "rustc");
    let compiler = capture(Command::new(&rustc).arg("-vV"), &directory, "rustc")?;
    let compiler = text(&compiler.stdout)?;
    let host = compiler
        .lines()
        .find_map(|line| line.strip_prefix("host: "))
        .context("rustc host missing")?;
    ensure!(
        host == "x86_64-unknown-linux-gnu",
        "dist currently supports native x86-64 GNU/Linux, not {host}"
    );
    for name in ["tar", "sha256sum", "readelf"] {
        capture(Command::new(name).arg("--version"), &directory, name)?;
    }
    let mut cargo = Command::new(tool("CARGO", "cargo"));
    cargo
        .current_dir(root)
        .args([
            "build",
            "--locked",
            "-p",
            package,
            "--bin",
            package,
            "--release",
            "--no-default-features",
            "--target",
            host,
            "--message-format=json-render-diagnostics",
            "--target-dir",
        ])
        .arg(root.join("target/dist-build"))
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env(
            "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS",
            format!("-Ctarget-cpu={}", options.cpu()),
        )
        .env("CARGO_PROFILE_RELEASE_STRIP", "debuginfo")
        .env("CARGO_INCREMENTAL", "0");
    if !features.is_empty() {
        cargo.args(["--features", &features.join(",")]);
    }
    if let Some(jobs) = options.jobs {
        cargo.args(["--jobs", &jobs.to_string()]);
    }
    device_images(root, &options, &directory, &mut cargo)?;
    let built = capture(&mut cargo, &directory, "cargo-build")?;
    let Artifacts {
        executable: binary,
        packages: compiled,
        ptx,
    } = artifacts(&built.stdout, package)?;
    if backends.contains(&"cuda") {
        ensure!(!ptx.is_empty(), "Cargo reported no PTX module for the CUDA backend");
        for path in &ptx {
            let module = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
            let header = PtxHeader::parse(&module)
                .map_err(anyhow::Error::msg)
                .with_context(|| path.display().to_string())?;
            clumsy_kernels_artifact::cuda::ensure_ptx_level(&header, &options.cuda_ptx)
                .with_context(|| path.display().to_string())?;
        }
    }
    let mut metadata = Command::new(tool("CARGO", "cargo"));
    metadata.current_dir(root).args([
        "metadata",
        "--locked",
        "--offline",
        "--format-version=1",
        "--filter-platform",
        host,
    ]);
    if !features.is_empty() {
        metadata.args([
            "--features",
            &features
                .iter()
                .map(|f| format!("{package}/{f}"))
                .collect::<Vec<_>>()
                .join(","),
        ]);
    }
    let metadata = capture(&mut metadata, &directory, "metadata")?;
    let metadata: Value = serde_json::from_slice(&metadata.stdout)?;
    let packages = metadata["packages"].as_array().context("metadata packages missing")?;
    let application = packages
        .iter()
        .find(|p| p["name"] == package)
        .context("application missing")?;
    let version = application["version"].as_str().context("application version missing")?;
    let flavor = if backends.is_empty() {
        "cpu".to_owned()
    } else {
        format!("cpu-{}", backends.join("-"))
    };
    let stem = format!("{package}-{version}-{host}-{}-{flavor}", options.cpu());
    let staging = directory.join("stage");
    let bundle = staging.join(&stem);
    fs::create_dir_all(bundle.join("bin"))?;
    fs::copy(&binary, bundle.join("bin").join(package))?;
    let checkout = Checkout::read(root)?;
    for file in ["LICENSE-MIT", "LICENSE-APACHE", "Cargo.lock"] {
        checkout.copy_file(&root.join(file), &bundle.join(file))?;
    }
    let device_notices = retain_device_notices(&bundle, &device_notices)?;
    let supplements: Value = serde_json::from_str(include_str!("../dist-licenses.json"))?;
    let mut inventory = Vec::new();
    for (id, enabled) in compiled {
        let p = packages
            .iter()
            .find(|p| p["id"] == id)
            .with_context(|| format!("missing metadata for {id}"))?;
        let name = p["name"].as_str().context("package name missing")?;
        let version = p["version"].as_str().context("package version missing")?;
        let path = format!("sources/{name}-{version}");
        retain_package(&checkout, p, &bundle.join(&path), &supplements)?;
        inventory.push(
            json!({"name":name,"version":version,"license":p["license"],"repository":p["repository"],
            "source":p["source"],"build_feature_union":enabled,"sources_and_notices":path}),
        );
    }
    let sysroot = capture(Command::new(&rustc).args(["--print", "sysroot"]), &directory, "sysroot")?;
    let sysroot = Path::new(text(&sysroot.stdout)?);
    let rust_notices = bundle.join("licenses/rust");
    for (source, destination) in [
        ("share/doc/rust/COPYRIGHT-library.html", "COPYRIGHT-library.html"),
        ("share/doc/rust/licenses", "licenses"),
        (
            "lib/rustlib/src/rust/library/compiler-builtins/LICENSE.txt",
            "compiler-builtins-LICENSE.txt",
        ),
        (
            "lib/rustlib/src/rust/library/compiler-builtins/libm/LICENSE.txt",
            "libm-LICENSE.txt",
        ),
    ] {
        copy_sources(&sysroot.join(source), &rust_notices.join(destination))
            .context("retain matching Rust runtime notices (rust-docs and rust-src must be installed)")?;
    }
    let dynamic = capture(
        Command::new("readelf")
            .args(["--dynamic", "--version-info"])
            .arg(&binary),
        &directory,
        "runtime-libraries",
    )?;
    fs::write(bundle.join("runtime-libraries.txt"), &dynamic.stdout)?;
    let revision = capture(
        Command::new("git").current_dir(root).args(["rev-parse", "HEAD"]),
        &directory,
        "revision",
    )?;
    let status = capture(
        Command::new("git").current_dir(root).args(["status", "--porcelain"]),
        &directory,
        "status",
    )?;
    let build = json!({"package":package,"version":version,"target":host,"target_cpu":options.cpu(),
        "features":features,"rustc":compiler,"source_revision":text(&revision.stdout)?,"source_dirty":!status.stdout.is_empty(),
        "cuda_sm":backends.contains(&"cuda").then_some(options.cuda_sm),
        "cuda_ptx":backends.contains(&"cuda").then_some(&options.cuda_ptx),
        "hip_gfx":backends.contains(&"hip").then_some(&options.hip_gfx),
        "device_library_notice_inputs":device_notices,
        "notice_scope":"All Cargo-emitted build packages, including build-only dependencies; not a claim that every object is linked.",
        "packages":inventory});
    fs::write(bundle.join("build.json"), serde_json::to_vec_pretty(&build)?)?;
    fs::write(
        bundle.join("README.txt"),
        format!(
            "Clumsy inference release\n\nCPU requirement: {}. Target: {host}.\n\
        Backends: {flavor}. Model downloading and logging are enabled.\n\
        Selected GPU kernel images are embedded; target details are in build.json.\n\
        GPU runtimes/drivers are external; no vendor runtime libraries are bundled.\n\
        runtime-libraries.txt records ELF shared-library and symbol-version requirements.\n\
        This is not a static binary or a promise of compatibility with older Linux systems.\n\n\
        Run: ./bin/clumsy-inference devices\n\
        Run: ./bin/clumsy-inference serve MODEL-OR-LOCAL-DIRECTORY --device cpu\n\
        Select --device 'cuda(0)' or 'hip(0)' for a compatible GPU.\n\
        Run: ./bin/clumsy-inference self-test --output NEW-DIRECTORY\n\
        The self-test checks transfers and weight save/load, not GPU arithmetic.\n\n\
        Keep the license texts and sources with redistributions. sources/ includes\n\
        build-only dependencies and nested notices. Local package snapshots contain\n\
        Git-tracked files only. File symlinks are flattened.\n\
        These are notice/source snapshots, not independently publishable Cargo packages\n\
        or a promise of a standalone rebuildable workspace. build.json records inputs;\n\
        Cargo.lock is the workspace lockfile and also contains packages not in this build.\n\
        licenses/rust/ contains the matching Rust standard-library/runtime notices.\n",
            options.cpu()
        ),
    )?;
    let partial = directory.join(format!("{stem}.tar.gz.partial"));
    capture(
        Command::new("tar")
            .args(["-czf"])
            .arg(&partial)
            .arg("-C")
            .arg(&staging)
            .arg(&stem),
        &directory,
        "archive",
    )?;
    let unpacked = directory.join("verify");
    fs::create_dir(&unpacked)?;
    capture(
        Command::new("tar")
            .args(["-xzf"])
            .arg(&partial)
            .arg("-C")
            .arg(&unpacked),
        &directory,
        "unpack",
    )?;
    capture(
        Command::new(unpacked.join(&stem).join("bin").join(package))
            .args(["self-test", "--device", "cpu", "--output"])
            .arg(directory.join("smoke-weights")),
        &directory,
        "smoke",
    )?;
    let archive = directory.join(format!("{stem}.tar.gz"));
    fs::rename(&partial, &archive)?;
    let checksum = capture(
        Command::new("sha256sum")
            .current_dir(&directory)
            .arg(archive.file_name().unwrap()),
        &directory,
        "checksum",
    )?;
    fs::write(directory.join(format!("{stem}.tar.gz.sha256")), &checksum.stdout)?;
    for path in [staging, unpacked, directory.join("smoke-weights")] {
        fs::remove_dir_all(path)?;
    }
    println!("DIST_PASS {}", archive.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn release_cpu_and_backend_selection() {
        for (args, cpu, features) in [
            (vec!["xtask", "dist", "inference"], "x86-64-v3", vec!["cuda", "hip"]),
            (
                vec!["xtask", "dist", "inference", "--avx512"],
                "x86-64-v4",
                vec!["cuda", "hip"],
            ),
            (vec!["xtask", "dist", "inference", "--cpu-only"], "x86-64-v3", vec![]),
            (
                vec!["xtask", "dist", "inference", "--features", "hip,cuda,cuda"],
                "x86-64-v3",
                vec!["cuda", "hip"],
            ),
        ] {
            let crate::Task::Dist(options) = crate::Cli::parse_from(args).task.unwrap() else {
                panic!()
            };
            assert_eq!(options.cpu(), cpu);
            assert_eq!(options.backends(), features);
            assert!(options.features().contains(&"hf-hub"));
            assert!(options.features().contains(&"logforth"));
            assert_eq!(options.features().contains(&"built-in"), !features.is_empty());
            assert_eq!(options.features().contains(&"bundle"), features.contains(&"cuda"));
            assert_eq!(options.cuda_sm, 89);
            assert_eq!(options.cuda_ptx, "ptx88");
            assert_eq!(options.hip_gfx, "gfx1201");
        }
        for args in [
            vec!["xtask", "dist", "inference", "--cpu-only", "--features", "cuda"],
            vec!["xtask", "dist", "inference", "--features", "built-in"],
            vec!["xtask", "dist", "unknown"],
        ] {
            assert!(crate::Cli::try_parse_from(args).is_err());
        }
    }

    fn fixture() -> PathBuf {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("target")
            .join(format!(
                "dist-test-{}-{}",
                std::process::id(),
                SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
            ));
        fs::create_dir_all(&root).unwrap();
        root.canonicalize().unwrap()
    }

    #[test]
    fn source_snapshot_keeps_tracked_notices_but_not_local_files() {
        let root = fixture();
        let source = root.join("source");
        fs::create_dir_all(source.join("native")).unwrap();
        fs::write(source.join("Cargo.toml"), "[package]\nname = 'fixture'\n").unwrap();
        fs::write(source.join(".gitignore"), "target/\ntests/fixtures/generated/\n").unwrap();
        fs::write(
            source.join("native/source.c"),
            "/* Original inline permission notice */\n",
        )
        .unwrap();
        fs::write(root.join("LICENSE"), "Original full license\n").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("../LICENSE", source.join("LICENSE")).unwrap();
        #[cfg(not(unix))]
        fs::copy(root.join("LICENSE"), source.join("LICENSE")).unwrap();
        for args in [&["init", "--quiet"][..], &["add", "LICENSE", "source"]] {
            assert!(
                Command::new("git")
                    .current_dir(&root)
                    .args(args)
                    .status()
                    .unwrap()
                    .success()
            );
        }
        fs::create_dir(source.join("target")).unwrap();
        fs::write(source.join("target/not-source"), "build output").unwrap();
        fs::create_dir_all(source.join("tests/fixtures/generated")).unwrap();
        fs::write(source.join("tests/fixtures/generated/weights.safetensors"), "ignored").unwrap();
        fs::write(source.join("native/local notes"), "untracked").unwrap();
        let checkout = Checkout::read(&root).unwrap();
        let package = json!({"manifest_path": source.join("Cargo.toml"), "source": null, "license_file": "../LICENSE"});
        let copied = root.join("copied");
        retain_package(&checkout, &package, &copied, &json!([])).unwrap();
        assert_eq!(
            fs::read(copied.join("native/source.c")).unwrap(),
            fs::read(source.join("native/source.c")).unwrap()
        );
        assert_eq!(
            fs::read(copied.join("LICENSE")).unwrap(),
            fs::read(root.join("LICENSE")).unwrap()
        );
        assert!(
            !fs::symlink_metadata(copied.join("LICENSE"))
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert!(!copied.join("target").exists());
        assert!(!copied.join("tests").exists());
        assert!(!copied.join("native/local notes").exists());
        assert_eq!(
            fs::read_to_string(copied.join("LICENSE-declared")).unwrap(),
            "Original full license\n"
        );
        assert!(has_license(&copied).unwrap());
        #[cfg(unix)]
        {
            fs::remove_file(source.join("LICENSE")).unwrap();
            std::os::unix::fs::symlink("native/local notes", source.join("LICENSE")).unwrap();
            assert!(retain_package(&checkout, &package, &root.join("bad-link"), &json!([])).is_err());
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn registry_snapshot_retains_nested_notices_outside_the_checkout() {
        let root = fixture();
        let source = root.join("registry");
        fs::create_dir_all(source.join("native")).unwrap();
        fs::write(source.join("LICENSE"), "License\n").unwrap();
        fs::write(source.join("native/NOTICE"), "Native notice\n").unwrap();
        let checkout = Checkout {
            root: root.join("checkout"),
            tracked: BTreeSet::new(),
        };
        let package = json!({"manifest_path": source.join("Cargo.toml"), "source": "registry+https://example.org"});
        let copied = root.join("copied");
        retain_package(&checkout, &package, &copied, &json!([])).unwrap();
        assert_eq!(
            fs::read_to_string(copied.join("native/NOTICE")).unwrap(),
            "Native notice\n"
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn notice_metadata_locates_the_bundled_copy() {
        let root = fixture();
        let bundle = root.join("bundle");
        let input = root.join("local-sdk-notice.txt");
        fs::write(&input, "Device license\n").unwrap();
        let notices = retain_device_notices(&bundle, &[("cuda", &input)]).unwrap();
        assert_eq!(notices, json!([["cuda", "licenses/cuda-device-libraries.txt"]]));
        let archived = bundle.join(notices[0][1].as_str().unwrap());
        assert_eq!(fs::read(archived).unwrap(), fs::read(input).unwrap());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cargo_artifacts_select_binary_and_retain_host_and_target_features() {
        let messages = [
            json!({"reason":"compiler-artifact","package_id":"dependency","features":["host"],"target":{"name":"helper"}}),
            json!({"reason":"compiler-artifact","package_id":"dependency","features":["target"],"target":{"name":"helper"},
                "filenames":["/build/nvptx/libunary.ptx","/build/nvptx/libunary.rlib"]}),
            json!({"reason":"compiler-artifact","package_id":"application","features":["cuda"],
                "target":{"name":"clumsy-inference"},"profile":{"test":false},"executable":"/build/clumsy-inference"}),
        ].into_iter().map(|message| message.to_string()).collect::<Vec<_>>().join("\n");
        let built = artifacts(messages.as_bytes(), "clumsy-inference").unwrap();
        assert_eq!(built.executable, PathBuf::from("/build/clumsy-inference"));
        assert_eq!(
            built.packages["dependency"]
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            ["host", "target"]
        );
        assert_eq!(built.ptx, [PathBuf::from("/build/nvptx/libunary.ptx")]);
        assert!(artifacts(messages.as_bytes(), "other-binary").is_err());
    }

    #[test]
    fn a_requested_ptx_level_turns_off_every_higher_one() {
        let advertised =
            "    ptx86 - desc\n    ptx87\n    ptx32\n    ptx88\n    ptx90\n    sm_89\n\nCode-generation features";
        assert_eq!(ptx_final_state(advertised, "ptx88").unwrap(), "-ptx90,+ptx88");
        assert_eq!(
            ptx_final_state(advertised, "ptx86").unwrap(),
            "-ptx87,-ptx88,-ptx90,+ptx86"
        );
        assert_eq!(ptx_final_state(advertised, "ptx90").unwrap(), "+ptx90");
        assert!(ptx_final_state(advertised, "sm_89").is_err());
    }
}
