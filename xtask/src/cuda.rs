//! CUDA artifact inputs are explicit: a built-in family, a device crate's own
//! manifest, or PTX supplied by its author. Host registration is not discovery.
use super::{
    Family,
    Options,
    TARGET,
    advertised,
    capture,
    tool,
    verify_ptx,
};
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

pub(super) fn parse_module(value: &str) -> Result<(String, PathBuf)> {
    let (name, path) = value.split_once('=').context("expected --module NAME=PATH")?;
    clumsy_kernels_artifact::validate_module_name(name).map_err(anyhow::Error::msg)?;
    ensure!(!path.is_empty(), "empty path for module {name}");
    Ok((name.to_owned(), path.into()))
}

struct Input {
    name: String,
    family: Option<Family>,
    path: PathBuf,
    options: Options,
    features: Vec<String>,
    panic_enabled: bool,
}

fn input_options(family: Option<Family>, options: &Options) -> Options {
    let mut options = options.clone();
    options.ggml = family == Some(Family::Ggml) || (options.ggml && family == Some(Family::Nn));
    if family.is_none() && (!options.family.is_empty() || options.all_families) {
        options.features.clear();
        options.panic_messages = false;
    }
    options
}

fn inputs(root: &Path, options: &Options) -> Result<Vec<Input>> {
    ensure!(
        !options.ggml || options.all_families || options.family.iter().any(|f| matches!(f, Family::Ggml | Family::Nn)),
        "--ggml requires --family ggml, nn, or --all-families"
    );
    ensure!(
        options
            .features
            .iter()
            .all(|f| f.split(['/', '\\']).all(|p| !matches!(p, "" | "." | ".."))),
        "invalid path component in Cargo feature"
    );
    let mut inputs = Vec::new();
    let families = if options.all_families {
        Family::all_for_build(options.ggml).collect()
    } else {
        options.family.clone()
    };
    for family in families {
        ensure!(
            !inputs.iter().any(|i: &Input| i.family == Some(family)),
            "duplicate family {}",
            family.name()
        );
        inputs.push(Input {
            name: family.name().to_owned(),
            family: Some(family),
            options: input_options(Some(family), options),
            features: Vec::new(),
            panic_enabled: false,
            path: root
                .join("clumsy-kernels")
                .join(family.name())
                .join("Cargo.toml")
                .canonicalize()?,
        });
    }
    let mut names = HashSet::new();
    for (name, path) in &options.module {
        ensure!(names.insert(name.clone()), "duplicate image module {name}");
        inputs.push(Input {
            name: name.clone(),
            family: None,
            path: path.clone(),
            options: input_options(None, options),
            features: Vec::new(),
            panic_enabled: false,
        });
    }
    ensure!(
        (options.features.is_empty() && !options.panic_messages && !options.ggml && !options.debug_assertions)
            || inputs
                .iter()
                .any(|i| i.path.file_name() == Some(OsStr::new("Cargo.toml"))),
        "Cargo features and debug assertions require a Rust kernel input"
    );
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
            let output = Command::new(tool("CARGO", "cargo"))
                .current_dir(input.path.parent().context("manifest needs a parent")?)
                .args([
                    "-Zbindeps",
                    "metadata",
                    "--no-deps",
                    "--format-version=1",
                    "--locked",
                    "--manifest-path",
                ])
                .arg(&input.path)
                .output()
                .context("run cargo metadata")?;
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
                input.family.map(|f| format!("image-{}", f.name())),
            ))
        })
        .collect();
    let mut names = HashSet::new();
    for (input, package) in inputs.iter_mut().zip(packages) {
        if let Some(package) = package {
            let package_name = package["name"].as_str().context("package name")?;
            let author = clumsy_kernels_artifact::metadata::ImageMetadata::from_package(package)?;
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
            let own_alias = input.family.map(|f| format!("image-{}", f.name()));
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
            if input.options.ggml {
                input.features.push("ggml".into());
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
    store: Option<clumsy_kernels_artifact::ImageStore>,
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
            let module = clumsy_kernels_artifact::PtxModule::parse(&text).map_err(anyhow::Error::msg)?;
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
                "artifact_target":target, "package_id":package_id, "package":self.family.map(Family::package),
                "ptx":options.ptx, "profile":options.profile(), "debug":options.debug(),
                "strip":options.strip(), "features":self.features, "rustflags":compilation.flags, "entries":entries
            });
            (options.prepare_ptx(text), directory, options.ptxas_flags(), report)
        };
        report["module"] = json!(self.name);
        report["family"] = json!(self.family.map(Family::name));
        report["input"] = json!(self.path);
        report["sm"] = json!(options.sm);
        let ptx = directory.join(format!("{}.ptx", self.name));
        let cubin = directory.join(format!("{}.cubin", self.name));
        let module = clumsy_kernels_artifact::PtxModule::parse(&text).map_err(anyhow::Error::msg)?;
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
                clumsy_kernels_artifact::ImageStore::for_build(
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
                clumsy_kernels_artifact::Backend::Cuda,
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
            plugin = Some(clumsy_kernels_artifact::native::prepare_plugin(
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
            "--locked",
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
    if let Some(path) = &plugin {
        cargo
            .env("CLUMSY_NVPTX_OPT_PLUGIN", path)
            .env("CLUMSY_NATIVE_PLUGIN", path);
    }
    if batch {
        cargo.arg("-p").arg(clumsy_kernels_artifact::image_build::PACKAGE);
        for job in jobs {
            let family = job.family.context("expected a built-in family")?;
            clumsy_kernels_artifact::image_build::select(&mut cargo, family.name(), &job.features);
        }
    } else {
        cargo.args(["--crate-type=cdylib", "--features", &first.features.join(",")]);
    }
    let records = capture(&mut cargo, directory, "cargo")?.stdout;
    Ok(Compilation { records, flags })
}

pub(super) fn build(root: &Path, mut options: Options) -> Result<()> {
    let portable = match std::env::var("CLUMSY_CUDA_PORTABLE") {
        Err(std::env::VarError::NotPresent) => false,
        Ok(v) if v == "0" => false,
        Ok(v) if v == "1" => true,
        _ => anyhow::bail!("CLUMSY_CUDA_PORTABLE must be 0 or 1"),
    };
    // Preflight and every target worker must classify the same input, even if
    // the caller's path is a symlink with a different extension.
    for (name, path) in &mut options.module {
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
            options
                .module
                .iter()
                .all(|(_, path)| path.extension() != Some(OsStr::new("ptx"))),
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
            || options
                .module
                .iter()
                .all(|(_, path)| path.extension() != Some(OsStr::new("ptx"))),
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
                || options
                    .module
                    .iter()
                    .all(|(_, path)| path.extension() != Some(OsStr::new("ptx"))),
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
                scope.spawn(move || build_target(root, selected, portable))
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
                .map(clumsy_kernels_artifact::ImageStore::new)
                .unwrap_or_else(|| clumsy_kernels_artifact::ImageStore::distribution(root, vendor_math));
            let receipts: Vec<_> = jobs.iter().map(|job| job.directory.join("build.json")).collect();
            let inputs: Vec<_> = jobs
                .iter()
                .zip(&receipts)
                .map(|(job, receipt)| clumsy_kernels_artifact::archive::ArchiveInput {
                    target: job.report["sm"].as_str().unwrap(),
                    image: (!portable).then_some(job.cubin.as_path()),
                    receipt,
                    ptx: Some(&job.ptx),
                })
                .collect();
            let stored = store.publish_archive(name, clumsy_kernels_artifact::Backend::Cuda, &inputs)?;
            println!(
                "CUDA_DISTRIBUTION_PASS {} ({} targets)",
                stored.path.display(),
                inputs.len()
            );
        }
    }
    Ok(())
}

fn build_target(root: &Path, options: Options, portable: bool) -> Result<Vec<Assembly>> {
    let selected = inputs(root, &options)?;
    let families: Vec<_> = selected.iter().filter(|i| i.family.is_some()).collect();
    let batch = if families.is_empty() {
        None
    } else {
        let directory = root
            .join("target/kernels/cuda-build")
            .join(format!("{}-{}", options.sm, options.ptx));
        fs::create_dir_all(&directory)?;
        let directory = directory.canonicalize()?;
        ensure!(
            selected.iter().all(|input| !input.path.starts_with(&directory)),
            "a selected input is inside the shared CUDA build directory"
        );
        Some(compile(root, &options, &families, &directory)?)
    };
    let jobs = selected
        .iter()
        .map(|input| {
            input
                .prepare(root, &selected, batch.as_ref())
                .with_context(|| format!("prepare {}", input.name))
        })
        .collect::<Result<Vec<_>>>()?;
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
    fn input(family: Option<Family>, name: &str, options: &Options) -> Input {
        Input {
            name: name.into(),
            family,
            path: PathBuf::from("unused/Cargo.toml"),
            options: input_options(family, options),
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
    fn image_names_cannot_collide_after_metadata_resolution() {
        let options = crate::tests::parse(&["cuda", "--sm", "89", "--ptx", "8.8", "--family", "binary"]);
        let mut jobs = vec![
            input(Some(Family::Binary), "binary", &options),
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
    fn mixed_inputs_clear_downstream_features_before_panic_resolution() {
        let options = crate::tests::parse(&[
            "cuda",
            "--sm",
            "89",
            "--ptx",
            "8.8",
            "--family",
            "binary",
            "--features",
            "kernel-add",
            "--panic-messages",
        ]);
        let mut jobs = vec![
            input(Some(Family::Binary), "binary", &options),
            input(None, "custom", &options),
        ];
        let packages = [
            Some(package("clumsy-kernels-binary", "renamed", Some("verbose"))),
            Some(package("external", "ignored", None)),
        ];
        resolve_inputs(&mut jobs, &packages).unwrap();
        assert_eq!(jobs[0].name, "renamed");
        assert_eq!(jobs[1].name, "custom");
        assert_eq!(jobs[0].features, ["verbose", "kernel-add"]);
        assert_eq!(jobs[0].options.features, ["kernel-add"]);
        assert!(jobs[0].panic_enabled);
        assert!(jobs[1].features.is_empty() && jobs[1].options.features.is_empty());
        assert!(!jobs[1].panic_enabled);
        assert_eq!(jobs[0].options.variant(&jobs[0].features), "dev-verbose-kernel-add");
    }
    #[test]
    fn qualified_features_and_local_aliases_select_the_owning_panic_policy() {
        for selector in ["clumsy-kernels-unary/alias", "image-unary/alias"] {
            let mut options = crate::tests::parse(&["cuda", "--sm", "89", "--ptx", "8.8", "--family", "binary,unary"]);
            options.features = vec![selector.into()];
            let mut jobs = vec![
                input(Some(Family::Binary), "binary", &options),
                input(Some(Family::Unary), "unary", &options),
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
            clumsy_kernels_artifact::image_build::select(&mut cargo, "unary", &jobs[1].features);
            assert_eq!(
                cargo.get_args().collect::<Vec<_>>(),
                ["--features", "image-unary", "--features", "image-unary/alias"]
            );
        }
    }
    #[test]
    fn implicit_panic_is_not_an_explicit_selection_and_requires_a_declared_switch() {
        let options = crate::tests::parse(&[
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
                    let module = clumsy_kernels_artifact::PtxModule::parse(&source).unwrap();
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
}
