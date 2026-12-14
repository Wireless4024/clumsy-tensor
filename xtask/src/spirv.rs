//! Shader entries for the WGPU provider, built from the kernel families and
//! published beside the native images as one SPIR-V archive per module, with
//! a WGSL archive and a receipt. `clumsy-kernels` embeds what it finds.
use crate::Family;
use anyhow::{
    Context,
    Result,
    ensure,
};
use clap::Args;
use clumsy_kernels_artifact::{
    ImageStore,
    SHADER_PROFILE,
    spirv::{
        self,
        BuildSpirv,
        Int64Policy,
    },
};
use serde_json::Value;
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
    /// U64/I64 representation, independent of native floating-point and subgroup support.
    #[arg(long, value_enum, default_value = "software")]
    int64: Int64Policy,
    /// Compress shader archives at zstd level 22 with a long window of 27.
    #[arg(long)]
    distribution: bool,
    /// Image directory to publish into; defaults to the workspace image store.
    #[arg(long)]
    store: Option<PathBuf>,
    #[arg(long)]
    toolchain: Option<String>,
    #[arg(long)]
    locked: bool,
    #[arg(long)]
    offline: bool,
    /// Shader entries lowered at once, divided between the families and
    /// rounded up for each; defaults to the available parallelism.
    #[arg(long)]
    jobs: Option<usize>,
}

/// One family donor. Entry eligibility and workgroups come from generated
/// source registrations, including for families without shader metadata.
struct Selection {
    family: Family,
    manifest: PathBuf,
    features: Vec<String>,
}

fn strings(value: &Value, what: &str) -> Result<Vec<String>> {
    value
        .as_array()
        .with_context(|| format!("{what} is not an array"))?
        .iter()
        .map(|item| {
            item.as_str()
                .map(str::to_owned)
                .with_context(|| format!("{what} holds a non-string"))
        })
        .collect()
}

/// Every family in catalogue order. Optional package features activate a
/// subsystem (such as GGML); they do not list shader symbols or dtypes.
fn selections(root: &Path, options: &Options) -> Result<Vec<Selection>> {
    let mut cargo = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    cargo
        .current_dir(root)
        .args(["-Zbindeps", "metadata", "--no-deps", "--format-version=1"]);
    if options.locked {
        cargo.arg("--locked");
    }
    if options.offline {
        cargo.arg("--offline");
    }
    let output = cargo.output().context("run cargo metadata for shader entries")?;
    ensure!(
        output.status.success(),
        "cargo metadata failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let metadata: Value = serde_json::from_slice(&output.stdout).context("parse cargo metadata")?;
    let packages = metadata["packages"]
        .as_array()
        .context("Cargo metadata has no packages")?;
    let mut selections = Vec::new();
    for &family in Family::ALL {
        let name = family.package();
        let package = packages
            .iter()
            .find(|package| package["name"].as_str() == Some(&name))
            .with_context(|| format!("workspace has no package {name}"))?;
        let declared = &package["metadata"]["clumsy"]["spirv"];
        selections.push(Selection {
            family,
            manifest: package["manifest_path"].as_str().context("manifest path")?.into(),
            features: if declared["features"].is_null() {
                Vec::new()
            } else {
                strings(&declared["features"], "metadata.clumsy.spirv.features").context(name)?
            },
        });
    }
    Ok(selections)
}

/// Discover and build every family concurrently, each in its own target
/// directory, then publish each module's archives and receipt.
pub fn build(root: &Path, options: Options) -> Result<()> {
    let store = options
        .store
        .clone()
        .map(ImageStore::new)
        .unwrap_or_else(|| ImageStore::workspace(root, false));
    fs::create_dir_all(store.directory())?;
    let selections = selections(root, &options)?;
    // The families run side by side, so they share the entry jobs.
    let jobs = options
        .jobs
        .or_else(|| std::thread::available_parallelism().ok().map(usize::from))
        .unwrap_or(1)
        .div_ceil(selections.len());
    let built = std::thread::scope(|scope| {
        let builds: Vec<_> = selections
            .iter()
            .map(|selection| {
                let name = selection.family.name();
                let request = BuildSpirv {
                    int64: options.int64,
                    manifest_path: selection.manifest.clone(),
                    package: None,
                    entry: Vec::new(),
                    workgroup_size: vec![64, 1, 1],
                    entry_workgroup_size: Vec::new(),
                    out_dir: root.join("target/kernels/spirv").join(name).join("out"),
                    target_dir: Some(root.join("target/kernels/spirv").join(name)),
                    toolchain: options.toolchain.clone(),
                    features: selection.features.clone(),
                    locked: options.locked,
                    offline: options.offline,
                    jobs: Some(jobs),
                    name: None,
                };
                scope.spawn(move || spirv::build(&request).with_context(|| format!("build {name} shaders")))
            })
            .collect();
        builds
            .into_iter()
            .map(|build| build.join().expect("shader build thread panicked"))
            .collect::<Vec<_>>()
    });
    let failures: Vec<_> = built
        .iter()
        .filter_map(|result| result.as_ref().err().map(|error| format!("{error:#}")))
        .collect();
    ensure!(
        failures.is_empty(),
        "shader publication refused:\n{}",
        failures.join("\n")
    );
    let built = built.into_iter().collect::<Result<Vec<_>>>()?;
    for (selection, entries) in selections.iter().zip(&built) {
        if entries.is_empty() {
            if store.withdraw_shaders(selection.family.name(), SHADER_PROFILE)? {
                eprintln!("SPIRV_STORE_WITHDRAWN {}", selection.family.name());
            }
            continue;
        }
        let compression = if options.distribution {
            clumsy_kernels_artifact::archive::Compression::Distribution
        } else {
            clumsy_kernels_artifact::archive::Compression::Development
        };
        let stored = store.publish_shaders(selection.family.name(), SHADER_PROFILE, entries, compression)?;
        eprintln!("SPIRV_STORE_PASS {} ({} entries)", stored.path.display(), entries.len());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn shader_cli_uses_the_shared_int64_policy() {
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            options: Options,
        }
        assert_eq!(
            Cli::try_parse_from(["spirv"]).unwrap().options.int64,
            Int64Policy::Software
        );
        for (value, expected) in [("software", Int64Policy::Software), ("native", Int64Policy::Native)] {
            assert_eq!(
                Cli::try_parse_from(["spirv", "--int64", value]).unwrap().options.int64,
                expected
            );
        }
        assert!(Cli::try_parse_from(["spirv", "--int64", "guess"]).is_err());
    }
}
