//! CUDA compilation, assembly and publication shared by all author frontends.
use crate::{
    PtxHeader,
    cuda_config::{
        parse_ptx,
        parse_sm,
    },
    toolchain::{
        capture,
        tool,
    },
};
use clap::Args;

pub const TARGET: &str = "nvptx64-nvidia-cuda";
pub const HELP: &str = "Build Rust device libraries as PTX and cubin, rebuilding core/alloc for the selected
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
Repeat --module NAME=PATH to build kernel crates (directory or Cargo.toml) or existing .ptx files.
Rust inputs use the native NVPTX scheduler wrapper unless --no-scheduler-overrides is set.
Existing PTX keeps its own ISA and debug information; --sm selects the cubin target.
Existing kernel numerical/check policies are unchanged; existing PTX that declares a
debug target is assembled with ptxas -O0.
";

#[derive(Args, Clone, Debug, Eq, PartialEq)]
pub struct Options {
    /// Require an existing lockfile without changing dependency resolution.
    #[arg(long)]
    pub locked: bool,
    /// Resolve dependencies using only the local Cargo cache.
    #[arg(long)]
    pub offline: bool,
    /// Downstream kernel crate directory, Cargo.toml or PTX file; repeatable.
    #[arg(long, value_name = "NAME=PATH", value_parser = parse_module)]
    pub module: Vec<(String, PathBuf)>,
    /// Publish loader-shaped images and receipts to this directory, including selections.
    #[arg(long)]
    pub out_dir: Option<PathBuf>,
    /// Comma-separated GPU architectures with optional per-SM ISA, e.g. sm80:ptx70,sm89:ptx88,120.
    #[arg(long, value_name = "SM", value_parser = parse_sms)]
    pub sm: String,
    /// Publish one solid tar.zst per module with all cubins and the highest SM's PTX.
    #[arg(long)]
    pub distribution: bool,
    /// PTX ISA for SMs without an override, e.g. 8.7 or ptx87.
    #[arg(long, value_name = "PTX", value_parser = parse_ptx)]
    pub ptx: String,
    /// Strip device debug information unless --line-info is selected.
    #[arg(long, overrides_with = "release")]
    pub release: bool,
    /// Keep source line information in a --release build; other builds always keep it.
    #[arg(long, overrides_with = "line_info")]
    pub line_info: bool,
    /// Enable device debug assertions, independently of debug information and panic messages.
    #[arg(long)]
    pub debug_assertions: bool,
    /// Use the normal Cargo linker without Clumsy's LLVM scheduler overrides for Rust inputs.
    #[arg(long)]
    pub no_scheduler_overrides: bool,
    /// Lower NoAlias loads with the standard linker (requires matching LLVM 23 SDK).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub noalias: bool,
    /// Enable device panic messages and source locations.
    #[arg(long, overrides_with = "panic_messages")]
    pub panic_messages: bool,
    /// Device-package Cargo features, e.g. kernel-add,dtype-f64.
    #[arg(long, value_delimiter = ',')]
    pub features: Vec<String>,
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
pub fn ensure_ptx_level(header: &PtxHeader, requested: &str) -> Result<()> {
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

use anyhow::{
    Context,
    Result,
    ensure,
};
use serde_json::{
    Value,
    json,
};
use std::{
    collections::HashSet,
    ffi::OsStr,
    fs,
    path::{
        Path,
        PathBuf,
    },
    process::Command,
    sync::atomic::{
        AtomicUsize,
        Ordering,
    },
    thread,
};

pub fn parse_module(value: &str) -> Result<(String, PathBuf)> {
    let (name, path) = value.split_once('=').context("expected --module NAME=PATH")?;
    crate::validate_module_name(name).map_err(anyhow::Error::msg)?;
    ensure!(!path.is_empty(), "empty path for module {name}");
    Ok((name.to_owned(), path.into()))
}

struct Input {
    name: String,
    family: Option<Box<str>>,
    path: PathBuf,
    options: Options,
    features: Vec<String>,
    panic_enabled: bool,
}

/// An explicit input selected by a frontend. `family` identifies a workspace
/// image-build dependency; the frontend alone supplies its manifest and policy.
#[derive(Clone, Debug)]
pub struct Request {
    pub name: Box<str>,
    pub family: Option<Box<str>>,
    pub path: PathBuf,
    pub options: Options,
    pub implicit_features: Box<[String]>,
}
impl Options {
    pub fn requests(&self) -> Vec<Request> {
        self.module
            .iter()
            .map(|(name, path)| Request {
                name: name.as_str().into(),
                family: None,
                path: path.clone(),
                options: self.clone(),
                implicit_features: Box::new([]),
            })
            .collect()
    }
}
fn validate_requests(requests: &[Request]) -> Result<()> {
    ensure!(
        requests
            .iter()
            .any(|request| request.path.file_name() == Some(OsStr::new("Cargo.toml")))
            || requests.iter().all(|request| request.options.features.is_empty()
                && !request.options.panic_messages
                && !request.options.debug_assertions
                && request.implicit_features.is_empty()),
        "Cargo features and debug assertions require a Rust kernel input"
    );
    Ok(())
}
fn inputs(requests: &[Request]) -> Result<Vec<Input>> {
    validate_requests(requests)?;
    let mut inputs = Vec::with_capacity(requests.len());
    for request in requests {
        ensure!(
            request
                .options
                .features
                .iter()
                .all(|f| f.split(['/', '\\']).all(|p| !matches!(p, "" | "." | ".."))),
            "invalid path component in Cargo feature"
        );
        inputs.push(Input {
            name: request.name.to_string(),
            family: request.family.clone(),
            path: request.path.clone(),
            options: request.options.clone(),
            features: request.implicit_features.to_vec(),
            panic_enabled: false,
        });
    }
    // One metadata query supplies every member of a workspace; reuse it across
    // built-in families and query independent downstream workspaces only as needed.
    let mut known = Vec::new();
    let mut packages = Vec::new();
    for input in &inputs {
        if input.path.extension() == Some(OsStr::new("ptx")) {
            packages.push(None);
            continue;
        }
        let matches = |p: &&Value| p["manifest_path"].as_str().map(Path::new) == Some(&input.path);
        if !known.iter().any(|p: &Value| matches(&p)) {
            let mut metadata = Command::new(tool("CARGO", "cargo"));
            metadata
                .current_dir(input.path.parent().context("manifest needs a parent")?)
                .args([
                    "-Zbindeps",
                    "metadata",
                    "--no-deps",
                    "--format-version=1",
                    "--manifest-path",
                ])
                .arg(&input.path);
            if input.options.locked {
                metadata.arg("--locked");
            }
            if input.options.offline {
                metadata.arg("--offline");
            }
            let output = metadata.output().context("run cargo metadata")?;
            ensure!(
                output.status.success(),
                "cargo metadata failed: {}",
                clumsy_simd::utf8::from_utf8_lossy(&output.stderr)
            );
            let metadata: Value = serde_json::from_slice(&output.stdout)?;
            known.extend(
                metadata["packages"]
                    .as_array()
                    .context("Cargo metadata has no packages")?
                    .iter()
                    .cloned(),
            );
        }
        packages.push(Some(
            known
                .iter()
                .find(matches)
                .context("metadata did not contain the selected manifest")?
                .clone(),
        ));
    }
    resolve_inputs(&mut inputs, &packages)?;
    Ok(inputs)
}

fn resolve_inputs(inputs: &mut [Input], packages: &[Option<Value>]) -> Result<()> {
    let owners: Vec<_> = inputs
        .iter()
        .zip(packages)
        .filter_map(|(input, package)| {
            Some((
                package.as_ref()?["name"].as_str()?.to_owned(),
                input.family.as_ref().map(|f| format!("image-{f}")),
            ))
        })
        .collect();
    let mut names = HashSet::new();
    for (input, package) in inputs.iter_mut().zip(packages) {
        if let Some(package) = package {
            let package_name = package["name"].as_str().context("package name")?;
            let author = crate::metadata::ImageMetadata::from_package(package)?;
            input.name = author
                .resolve(
                    package_name,
                    input.family.is_none().then_some(input.name.as_str()),
                    None,
                    None,
                    None,
                    false,
                )?
                .module;
            let own_alias = input.family.as_ref().map(|f| format!("image-{f}"));
            // A package-qualified request belongs to its selected package; unknown
            // dependency selectors remain Cargo's responsibility. Keep explicit
            // requests separate from implicit flags for selected-image isolation.
            input.options.features.retain_mut(|feature| {
                let Some((owner, name)) = feature.split_once('/') else {
                    return true;
                };
                if owner == package_name || own_alias.as_deref() == Some(owner) {
                    *feature = name.to_owned();
                    true
                } else {
                    !owners
                        .iter()
                        .any(|(package, alias)| package == owner || alias.as_deref() == Some(owner))
                }
            });
            if input.options.panic_messages {
                input.features.push(author.panic_messages.clone().with_context(|| {
                    format!("{package_name}: --panic-messages requires package.metadata.clumsy.image.panic-messages")
                })?);
            }
            input.features.extend(input.options.features.iter().cloned());
            input.panic_enabled = author.panic_enabled(package, &input.features);
        }
        ensure!(
            names.insert(input.name.clone()),
            "duplicate image module {}",
            input.name
        );
    }
    Ok(())
}

/// Identify the selected package by manifest, not by the caller's module alias,
/// the directory basename or an inferred Cargo library target name.
fn artifact(stdout: &[u8], manifest: &Path) -> Result<(PathBuf, Value, Value)> {
    let mut matches = Vec::new();
    for line in stdout.split(|b| *b == b'\n') {
        let Ok(record) = serde_json::from_slice::<Value>(line) else {
            continue;
        };
        if record["reason"] == "compiler-artifact"
            && record["manifest_path"].as_str().map(Path::new) == Some(manifest)
            && let Some(files) = record["filenames"].as_array()
        {
            for file in files.iter().filter_map(Value::as_str).filter(|f| f.ends_with(".ptx")) {
                matches.push((
                    PathBuf::from(file),
                    record["target"]["name"].clone(),
                    record["package_id"].clone(),
                ));
            }
        }
    }
    ensure!(
        matches.len() == 1,
        "expected one Cargo-produced PTX for {}, got {} (select the device package's manifest)",
        manifest.display(),
        matches.len()
    );
    Ok(matches.pop().unwrap())
}

struct Assembly {
    directory: PathBuf,
    ptx: PathBuf,
    cubin: PathBuf,
    flags: &'static [&'static str],
    report: Value,
    store: Option<crate::ImageStore>,
}

/// A previous export is a valid input, but must not be rebuilt under a batch
/// that still needs its old contents (including files in Cargo's target dir).
fn output_directory(directory: &Path, job: &Input, selected: &[Input]) -> Result<()> {
    let output = directory.join(format!("{}.ptx", job.name));
    let cargo = directory.join("cargo");
    let cargo = if job.path.file_name() == Some(OsStr::new("Cargo.toml")) && cargo.exists() {
        Some(cargo.canonicalize()?)
    } else {
        None
    };
    let output = if output.exists() {
        Some(output.canonicalize()?)
    } else {
        None
    };
    for input in selected {
        ensure!(
            !(output.as_ref() == Some(&input.path) && input.path != job.path)
                && !cargo.as_ref().is_some_and(|dir| input.path.starts_with(dir)),
            "building {} would overwrite selected input {}; use another module name",
            job.name,
            input.path.display()
        );
    }
    fs::create_dir_all(directory)?;
    Ok(())
}

impl Input {
    fn prepare(&self, root: &Path, selected: &[Input], batch: Option<&Compilation>) -> Result<Assembly> {
        let options = &self.options;
        let base = root.join("target/kernels");
        let base = if self.family.is_none() {
            base.join("downstream")
        } else {
            base
        }
        .join(&self.name);
        let (text, directory, flags, mut report) = if self.path.extension() == Some(OsStr::new("ptx")) {
            let text = fs::read_to_string(&self.path)?;
            let module = crate::PtxModule::parse(&text).map_err(anyhow::Error::msg)?;
            let isa = format!("ptx{}", module.header().version());
            let flags = module.header().ptxas_flags();
            let directory = base.join(format!("{}-{isa}", options.sm)).join("prebuilt");
            output_directory(&directory, self, selected)?;
            (text, directory, flags, json!({"ptx":isa}))
        } else {
            let directory = base
                .join(format!("{}-{}", options.sm, options.ptx))
                .join(options.variant(&self.features));
            output_directory(&directory, self, selected)?;
            let own;
            let compilation = if let Some(batch) = batch.filter(|_| self.family.is_some()) {
                batch
            } else {
                own = compile(root, options, &[self], &directory)?;
                &own
            };
            let (path, target, package_id) = artifact(&compilation.records, &self.path)?;
            let text = fs::read_to_string(path)?;
            let entries = verify_ptx(&text, options)?;
            let report = json!({
                "artifact_target":target, "package_id":package_id, "package":self.family.as_ref().map(|family| format!("clumsy-kernels-{family}")),
                "ptx":options.ptx, "profile":options.profile(), "debug":options.debug(),
                "strip":options.strip(), "features":self.features, "rustflags":compilation.flags, "entries":entries
            });
            (options.prepare_ptx(text), directory, options.ptxas_flags(), report)
        };
        report["module"] = json!(self.name);
        report["family"] = json!(self.family.as_deref());
        report["input"] = json!(self.path);
        report["sm"] = json!(options.sm);
        let ptx = directory.join(format!("{}.ptx", self.name));
        let cubin = directory.join(format!("{}.cubin", self.name));
        let module = crate::PtxModule::parse(&text).map_err(anyhow::Error::msg)?;
        let prepared = module.source();
        if ptx.canonicalize().ok().as_ref() != Some(&self.path) {
            // Replace this directory entry; a saved hard link must keep its old PTX.
            crate::toolchain::publish(&ptx, prepared.as_bytes())?;
        } else {
            ensure!(
                prepared == text.strip_suffix('\0').unwrap_or(&text),
                "prepared PTX would overwrite its marked input; use a separate input path"
            );
        }
        Ok(Assembly {
            directory,
            ptx,
            cubin,
            flags,
            report,
            store: if options.distribution {
                None
            } else {
                crate::ImageStore::for_build(
                    root,
                    self.features
                        .iter()
                        .any(|f| f.rsplit('/').next() == Some("vendor-math")),
                    options.isolated(),
                    options.out_dir.as_deref(),
                )
            },
        })
    }
}

impl Assembly {
    fn assemble(&self, exe: &OsStr, sm: &str) -> Result<()> {
        capture(
            Command::new(exe)
                .args(self.flags)
                .arg(format!("-arch={sm}"))
                .arg(&self.ptx)
                .arg("-o")
                .arg(&self.cubin),
            &self.directory,
            "ptxas",
        )?;
        let mut report = self.report.clone();
        report["ptxas_flags"] = json!(self.flags);
        report["ptx_path"] = json!(self.ptx);
        report["cubin_path"] = json!(self.cubin);
        fs::write(self.directory.join("build.json"), serde_json::to_vec_pretty(&report)?)?;
        if let Some(store) = &self.store {
            let image = store.publish(
                report["module"].as_str().expect("module name"),
                crate::Backend::Cuda,
                sm,
                &fs::read(&self.cubin)?,
                &serde_json::to_vec_pretty(&report)?,
            )?;
            println!("published image: {}", image.path.display());
        }
        if let Some(family) = report["family"].as_str() {
            println!(
                "CUDA_BUILD_PASS entries={} family={family} {}",
                report["entries"],
                self.directory.display()
            );
        } else {
            println!("CUDA_BUILD_PASS module={} {}", report["module"], self.cubin.display());
        }
        Ok(())
    }
}

struct Compilation {
    records: Vec<u8>,
    flags: Vec<String>,
}

/// A single package resolves features against its own manifest (including
/// dependency/feature selectors). Sibling families use the image build root.
fn compile(root: &Path, options: &Options, jobs: &[&Input], directory: &Path) -> Result<Compilation> {
    let first = jobs[0];
    let batch = jobs.len() > 1;
    let manifest = if batch {
        root.join("Cargo.toml")
    } else {
        first.path.clone()
    };
    let cwd = manifest.parent().context("manifest needs a parent")?;
    let rustc = tool("RUSTC", "rustc");
    for (query, requested) in [("target-cpus", &options.sm), ("target-features", &options.ptx)] {
        let output = capture(
            Command::new(&rustc)
                .current_dir(cwd)
                .args(["--target", TARGET, "--print", query]),
            directory,
            query,
        )?;
        ensure!(
            advertised(&clumsy_simd::utf8::from_utf8_lossy(&output.stdout), requested),
            "installed rustc/LLVM does not advertise {requested}"
        );
    }
    let mut flags = options.flags(jobs.iter().any(|job| job.panic_enabled));
    let mut plugin = None;
    if !options.no_scheduler_overrides && std::env::var_os("CARGO_TARGET_NVPTX64_NVIDIA_CUDA_LINKER").is_none() {
        flags.push(format!(
            "-Clinker={}",
            crate::nvptx_linker::prepare(root, &rustc)?
                .to_str()
                .context("non-UTF-8 NVPTX linker path")?
        ));
        if options.noalias {
            let version = capture(
                Command::new(&rustc).current_dir(cwd).arg("-vV"),
                directory,
                "rustc-version",
            )?;
            let version = clumsy_simd::utf8::from_utf8_owned(version.stdout)?;
            plugin = Some(crate::native::prepare_plugin(
                directory,
                &version,
                Command::new(&rustc).current_dir(cwd),
            )?);
            flags.push("--cfg=clumsy_noalias_plugin".to_owned());
        }
    }
    let mut cargo = Command::new(tool("CARGO", "cargo"));
    cargo
        .current_dir(cwd)
        .args([if batch { "build" } else { "rustc" }, "--manifest-path"])
        .arg(&manifest)
        .args([
            "--lib",
            "--no-default-features",
            "--target",
            TARGET,
            "--profile",
            options.profile(),
            "-Zbuild-std=core,alloc",
            "--message-format=json",
            "--target-dir",
        ])
        .arg(directory.join("cargo"))
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_TARGET_NVPTX64_NVIDIA_CUDA_RUSTFLAGS")
        .env_remove("CLUMSY_NVPTX_OPT_PLUGIN")
        .env_remove("CLUMSY_NATIVE_PLUGIN")
        .env("CARGO_ENCODED_RUSTFLAGS", flags.join("\x1f"));
    if options.locked {
        cargo.arg("--locked");
    }
    if options.offline {
        cargo.arg("--offline");
    }
    if let Some(path) = &plugin {
        cargo
            .env("CLUMSY_NVPTX_OPT_PLUGIN", path)
            .env("CLUMSY_NATIVE_PLUGIN", path);
    }
    if batch {
        cargo.arg("-p").arg(crate::image_build::PACKAGE);
        for job in jobs {
            let family = job.family.as_deref().context("expected an image-build dependency")?;
            crate::image_build::select(&mut cargo, family, &job.features);
        }
    } else {
        cargo.args(["--crate-type=cdylib", "--features", &first.features.join(",")]);
    }
    let records = capture(&mut cargo, directory, "cargo")?.stdout;
    Ok(Compilation { records, flags })
}

pub fn build(root: &Path, options: Options) -> Result<()> {
    let requests = options.requests();
    build_requests(root, options, requests)
}
/// Build explicit frontend requests using the same backend path as the CLI.
pub fn build_requests(root: &Path, options: Options, mut requests: Vec<Request>) -> Result<()> {
    ensure!(
        !requests.is_empty(),
        "select at least one kernel with --module NAME=PATH"
    );
    let portable = match std::env::var("CLUMSY_CUDA_PORTABLE") {
        Err(std::env::VarError::NotPresent) => false,
        Ok(v) if v == "0" => false,
        Ok(v) if v == "1" => true,
        _ => anyhow::bail!("CLUMSY_CUDA_PORTABLE must be 0 or 1"),
    };
    // Preflight and every target worker must classify the same input, even if
    // the caller's path is a symlink with a different extension.
    for request in &mut requests {
        let name = &request.name;
        let path = &mut request.path;
        if path.is_dir() {
            path.push("Cargo.toml");
        }
        *path = path
            .canonicalize()
            .with_context(|| format!("resolve {name}: {}", path.display()))?;
        ensure!(
            path.is_file()
                && (path.file_name() == Some(OsStr::new("Cargo.toml")) || path.extension() == Some(OsStr::new("ptx"))),
            "{name}: expected a kernel crate directory, Cargo.toml, or .ptx file"
        );
    }
    if portable {
        ensure!(
            options.distribution,
            "CLUMSY_CUDA_PORTABLE=1 requires --distribution (no ptxas or cubins)"
        );
        ensure!(
            requests
                .iter()
                .all(|request| request.path.extension() != Some(OsStr::new("ptx"))),
            "portable CUDA archives require Rust inputs, not externally assembled PTX"
        );
    }
    let targets: Vec<_> = options
        .sm
        .split(',')
        .map(|spec| spec.split_once(':').unwrap_or((spec, &options.ptx)))
        .collect();
    ensure!(
        !options.sm.contains(':')
            || requests
                .iter()
                .all(|request| request.path.extension() != Some(OsStr::new("ptx"))),
        "per-SM PTX versions require Rust inputs; an existing PTX file already has an ISA"
    );
    if options.distribution {
        ensure!(
            targets
                .iter()
                .all(|(sm, _)| sm.strip_prefix("sm_").and_then(|sm| sm.parse::<u32>().ok()).is_some()),
            "distribution archives require numeric SM targets; architecture suffixes are not runtime targets"
        );
        ensure!(
            targets.len() == 1
                || requests
                    .iter()
                    .all(|request| request.path.extension() != Some(OsStr::new("ptx"))),
            "multi-SM distribution requires Rust kernel inputs so each SM and the highest-target PTX are rebuilt"
        );
        ensure!(
            options.out_dir.is_some() || !options.isolated(),
            "selected distribution builds require --out-dir"
        );
    }
    // Every target starts together; each owns its target-specific Cargo cache.
    let groups = thread::scope(|scope| {
        let builds: Vec<_> = targets
            .iter()
            .map(|&(sm, ptx)| {
                let mut selected = options.clone();
                sm.clone_into(&mut selected.sm);
                ptx.clone_into(&mut selected.ptx);
                let mut requests = requests.clone();
                for request in &mut requests {
                    request.options.sm.clone_from(&selected.sm);
                    request.options.ptx.clone_from(&selected.ptx);
                }
                scope.spawn(move || build_target(root, selected, portable, requests))
            })
            .collect();
        builds
            .into_iter()
            .map(|build| build.join().expect("CUDA target worker panicked"))
            .collect::<Result<Vec<_>>>()
    })?;
    if options.distribution {
        let mut modules = std::collections::BTreeMap::<&str, Vec<&Assembly>>::new();
        for jobs in &groups {
            for job in jobs {
                modules
                    .entry(job.report["module"].as_str().unwrap())
                    .or_default()
                    .push(job);
            }
        }
        for (name, jobs) in modules {
            let vendor_math = jobs[0].report["features"].as_array().is_some_and(|features| {
                features.iter().any(|feature| {
                    feature
                        .as_str()
                        .is_some_and(|f| f.rsplit('/').next() == Some("vendor-math"))
                })
            });
            let store = options
                .out_dir
                .as_ref()
                .map(crate::ImageStore::new)
                .unwrap_or_else(|| crate::ImageStore::distribution(root, vendor_math));
            let receipts: Vec<_> = jobs.iter().map(|job| job.directory.join("build.json")).collect();
            let inputs: Vec<_> = jobs
                .iter()
                .zip(&receipts)
                .map(|(job, receipt)| crate::archive::ArchiveInput {
                    target: job.report["sm"].as_str().unwrap(),
                    image: (!portable).then_some(job.cubin.as_path()),
                    receipt,
                    ptx: Some(&job.ptx),
                })
                .collect();
            let stored = store.publish_archive(name, crate::Backend::Cuda, &inputs)?;
            println!(
                "CUDA_DISTRIBUTION_PASS {} ({} targets)",
                stored.path.display(),
                inputs.len()
            );
        }
    }
    Ok(())
}

fn build_target(root: &Path, options: Options, portable: bool, requests: Vec<Request>) -> Result<Vec<Assembly>> {
    let selected = inputs(&requests)?;
    let families: Vec<_> = selected.iter().filter(|i| i.family.is_some()).collect();
    let jobs = thread::scope(|scope| {
        let family_build = (!families.is_empty()).then(|| {
            let selected = &selected;
            let options = &options;
            scope.spawn(move || {
                let directory = root
                    .join("target/kernels/cuda-build")
                    .join(format!("{}-{}", options.sm, options.ptx));
                fs::create_dir_all(&directory)?;
                let directory = directory.canonicalize()?;
                ensure!(
                    selected.iter().all(|input| !input.path.starts_with(&directory)),
                    "a selected input is inside the shared CUDA build directory"
                );
                let batch = compile(root, options, &families, &directory)?;
                families
                    .into_iter()
                    .map(|input| {
                        input
                            .prepare(root, selected, Some(&batch))
                            .with_context(|| format!("prepare {}", input.name))
                    })
                    .collect::<Result<Vec<_>>>()
            })
        });
        let builds: Vec<_> = selected
            .iter()
            .filter(|input| input.family.is_none())
            .map(|input| {
                let selected = &selected;
                scope.spawn(move || {
                    input
                        .prepare(root, selected, None)
                        .with_context(|| format!("prepare {}", input.name))
                })
            })
            .collect();
        let mut jobs = match family_build {
            Some(build) => build.join().expect("CUDA family worker panicked")?,
            None => Vec::new(),
        };
        for build in builds {
            jobs.push(build.join().expect("CUDA module worker panicked")?);
        }
        Ok::<_, anyhow::Error>(jobs)
    })?;
    if portable {
        for job in &jobs {
            fs::write(
                job.directory.join("build.json"),
                serde_json::to_vec_pretty(&job.report)?,
            )?;
        }
        return Ok(jobs);
    }
    let exe = tool("PTXAS", "ptxas");
    // Modules assemble concurrently and every one keeps its own ptxas flags,
    // so its assembly does not depend on which other modules the call builds.
    let next = AtomicUsize::new(0);
    let workers = thread::available_parallelism().map_or(1, usize::from).min(jobs.len());
    thread::scope(|scope| {
        let workers = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        job.assemble(&exe, &options.sm)
                            .with_context(|| format!("assemble {}", job.ptx.display()))?;
                    }
                    Ok::<_, anyhow::Error>(())
                })
            })
            .collect::<Vec<_>>();
        workers
            .into_iter()
            .try_for_each(|worker| worker.join().expect("ptxas worker panicked"))
    })?;
    Ok(jobs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::{
        CommandFactory,
        Parser,
    };
    fn parse(args: &[&str]) -> Options {
        use clap::Parser;
        match crate::cli::Cli::try_parse_from(std::iter::once("artifact").chain(args.iter().copied()))
            .unwrap()
            .command
        {
            crate::cli::Task::Cuda(options) => options,
            _ => panic!("expected CUDA command"),
        }
    }

    fn input(family: Option<&str>, name: &str, options: &Options) -> Input {
        Input {
            name: name.into(),
            family: family.map(Into::into),
            path: PathBuf::from("unused/Cargo.toml"),
            options: options.clone(),
            features: Vec::new(),
            panic_enabled: false,
        }
    }
    fn package(name: &str, module: &str, panic: Option<&str>) -> Value {
        let mut image = json!({"module":module});
        let mut features = json!({"kernel-add":[]});
        if let Some(panic) = panic {
            image["panic-messages"] = json!(panic);
            features[panic] = json!([]);
            features["alias"] = json!([panic]);
        }
        json!({"name":name,"metadata":{"clumsy":{"image":image}},"features":features})
    }
    #[test]
    fn mixed_ptx_inputs_keep_rust_only_options_on_the_rust_side() {
        let options = parse(&[
            "cuda",
            "--sm",
            "89",
            "--ptx",
            "8.8",
            "--module",
            "raw=example.ptx",
            "--features",
            "feature",
            "--panic-messages",
            "--debug-assertions",
        ]);
        let mut requests = options.requests();
        assert!(validate_requests(&requests).is_err());
        let mut rust = requests[0].clone();
        rust.path = "kernel/Cargo.toml".into();
        requests.push(rust);
        validate_requests(&requests).unwrap();
    }
    #[test]
    fn image_names_cannot_collide_after_metadata_resolution() {
        let options = parse(&["cuda", "--sm", "89", "--ptx", "8.8"]);
        let mut jobs = vec![
            input(Some("binary"), "binary", &options),
            input(None, "renamed", &options),
        ];
        let packages = [
            Some(package("clumsy-kernels-binary", "renamed", None)),
            Some(package("external", "ignored", None)),
        ];
        assert!(
            resolve_inputs(&mut jobs, &packages)
                .unwrap_err()
                .to_string()
                .contains("duplicate image module renamed")
        );
    }
    #[test]
    fn qualified_features_and_local_aliases_select_the_owning_panic_policy() {
        for selector in ["clumsy-kernels-unary/alias", "image-unary/alias"] {
            let mut options = parse(&["cuda", "--sm", "89", "--ptx", "8.8"]);
            options.features = vec![selector.into()];
            let mut jobs = vec![
                input(Some("binary"), "binary", &options),
                input(Some("unary"), "unary", &options),
            ];
            let packages = [
                Some(package("clumsy-kernels-binary", "binary", Some("verbose"))),
                Some(package("clumsy-kernels-unary", "unary", Some("trace"))),
            ];
            resolve_inputs(&mut jobs, &packages).unwrap();
            assert!(jobs[0].features.is_empty() && !jobs[0].panic_enabled);
            assert_eq!(jobs[1].features, ["alias"]);
            assert!(jobs[1].panic_enabled);
            assert!(
                options
                    .flags(jobs.iter().any(|j| j.panic_enabled))
                    .iter()
                    .any(|f| f == "panic=abort")
            );
            let mut cargo = Command::new("cargo");
            crate::image_build::select(&mut cargo, "unary", &jobs[1].features);
            assert_eq!(
                cargo.get_args().collect::<Vec<_>>(),
                ["--features", "image-unary", "--features", "image-unary/alias"]
            );
        }
    }
    #[test]
    fn implicit_panic_is_not_an_explicit_selection_and_requires_a_declared_switch() {
        let options = parse(&[
            "cuda",
            "--sm",
            "89",
            "--ptx",
            "8.8",
            "--module",
            "custom=unused",
            "--panic-messages",
        ]);
        let mut jobs = vec![input(None, "custom", &options)];
        assert!(
            resolve_inputs(&mut jobs, &[Some(package("external", "default", None))])
                .unwrap_err()
                .to_string()
                .contains("requires package.metadata")
        );
        let mut jobs = vec![input(None, "custom", &options)];
        resolve_inputs(&mut jobs, &[Some(package("external", "default", Some("verbose")))]).unwrap();
        assert_eq!(jobs[0].features, ["verbose"]);
        assert!(jobs[0].options.features.is_empty());
    }
    #[test]
    fn raw_directives_ignore_comments_and_quoted_names() {
        let header = "/* .version 1.0 */ .version /* ISA */ 8.8\n";
        for (tail, flags) in [
            (".target\tsm_89, /* note */ debug // trailing note", &["-O0"][..]),
            (
                ".target sm_89 // debug\n.file 1 \".loc\"\n/* .loc 1 2 0 */",
                &["-O3"][..],
            ),
            (
                ".target sm_89\n.file 1 \"file.cu\"\n.loc 1 2 0",
                &["-O3", "--generate-line-info"][..],
            ),
        ] {
            assert_eq!(
                {
                    let source = format!("{header}{tail}");
                    let module = crate::PtxModule::parse(&source).unwrap();
                    (
                        format!("ptx{}", module.header().version()),
                        module.header().ptxas_flags(),
                    )
                },
                ("ptx88".into(), flags)
            );
        }
    }
    #[test]
    fn artifact_belongs_to_manifest_not_library_name() {
        let records = ["/dep/Cargo.toml", "/custom/Cargo.toml"].map(|m| json!({"reason":"compiler-artifact","manifest_path":m,"target":{"name":"renamed_lib"},"filenames":[format!("{m}.ptx")]}).to_string());
        let manifest = Path::new("/custom/Cargo.toml");
        assert_eq!(
            artifact(records.join("\n").as_bytes(), manifest).unwrap().0,
            Path::new("/custom/Cargo.toml.ptx")
        );
        assert!(artifact(records[0].as_bytes(), manifest).is_err());
        assert!(
            artifact(
                [&records[1], &records[1]].map(String::as_str).join("\n").as_bytes(),
                manifest
            )
            .is_err()
        );
    }
    #[test]
    fn profiles_and_target_selection_are_explicit() {
        let plain = parse(&["cuda", "--sm", "89", "--ptx", "8.7"]);
        assert!(plain.noalias);
        let ordinary = parse(&["cuda", "--sm", "89", "--ptx", "8.7", "--noalias=false"]);
        assert!(!ordinary.noalias);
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
        assert!(
            crate::cli::Cli::try_parse_from(["xtask", "amdgpu", "--gfx", "gfx1036,gfx1201", "--distribution"]).is_ok()
        );
        for args in [
            &["cuda", "--sm", "89,sm_89", "--ptx", "8.8"][..],
            &["cuda", "--sm", "89,", "--ptx", "8.8"],
            &["cuda", "--sm", "sm89:ptx88,89:ptx87", "--ptx", "8.8"],
            &["cuda", "--sm", "sm89:8.77", "--ptx", "8.8"],
            &["amdgpu", "--gfx", "gfx1201,gfx1201"],
            &["amdgpu", "--gfx", "gfx1036,"],
            &["amdgpu", "--gpu", "gfx1201"],
        ] {
            assert!(crate::cli::Cli::try_parse_from(std::iter::once("xtask").chain(args.iter().copied())).is_err());
        }
    }

    #[test]
    fn distribution_rejects_unsupported_inputs_before_compilation() {
        let case = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("cuda-distribution-preflight-{}", std::process::id()));
        let root = case.join("outputs");
        fs::create_dir_all(case.join("kernel")).unwrap();
        fs::write(
            case.join("kernel/Cargo.toml"),
            "[package]\nname='fixture'\nversion='0.1.0'\n",
        )
        .unwrap();
        let ptx = case.join("input.ptx");
        fs::write(&ptx, ".version 8.8\n.target sm_89\n.address_size 64\n").unwrap();
        #[cfg(unix)]
        let ptx = {
            let alias = case.join("input.alias");
            std::os::unix::fs::symlink(ptx, &alias).unwrap();
            alias
        };
        let rust = format!("external={}", case.join("kernel").display());
        let raw = format!("external={}", ptx.display());
        for (module, args, expected) in [
            (&rust, &["--sm", "89,90a", "--distribution"][..], "numeric SM"),
            (&raw, &["--sm", "80,89", "--distribution"][..], "Rust kernel inputs"),
            (
                &raw,
                &["--sm", "89:ptx87"][..],
                "per-SM PTX versions require Rust inputs",
            ),
            (
                &rust,
                &["--sm", "89", "--features", "kernel-add", "--distribution"][..],
                "require --out-dir",
            ),
        ] {
            let mut command = vec!["cuda", "--module", module, "--ptx", "8.8"];
            command.extend(args);
            let error = build(&root, parse(&command)).unwrap_err();
            assert!(error.to_string().contains(expected), "{error:#}");
            assert!(!root.exists(), "preflight started a build");
        }
        fs::remove_dir_all(case).unwrap();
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
            assert!(crate::cli::Cli::try_parse_from(std::iter::once("xtask").chain(args.iter().copied())).is_err());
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
        crate::cli::Cli::command().debug_assert();
        for args in [&["--help"][..], &["help"], &["cuda", "--help"], &["help", "cuda"]] {
            let error =
                crate::cli::Cli::try_parse_from(std::iter::once("xtask").chain(args.iter().copied())).unwrap_err();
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
            assert!(crate::cli::Cli::try_parse_from(std::iter::once("xtask").chain(args.iter().copied())).is_err());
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
    fn downstream_inputs_are_explicit_and_repeatable() {
        let args = [
            "cuda",
            "--sm=89",
            "--ptx=8.8",
            "--module=a=/some path/Cargo.toml",
            "--module=b=/input.ptx",
        ];
        let options = parse(&args);
        assert_eq!(
            options.module,
            [
                ("a".into(), "/some path/Cargo.toml".into()),
                ("b".into(), "/input.ptx".into())
            ]
        );
        for bad in ["../a=/input.ptx", "a=", "a", "=/input.ptx"] {
            assert!(
                crate::cli::Cli::try_parse_from(["xtask", "cuda", "--sm=89", "--ptx=8.8", "--module", bad]).is_err()
            );
        }
    }
}
