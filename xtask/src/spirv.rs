//! Shader entries for the WGPU provider, built from the kernel families and
//! published beside the native images as one SPIR-V archive per module, with
//! a WGSL archive and a receipt. `clumsy-kernels` embeds what it finds.
use crate::Family;
use anyhow::{
    Context,
    Result,
    ensure,
};
use clap::{
    Args,
    ValueEnum,
};
use serde_json::Value;
use std::{
    path::{
        Path,
        PathBuf,
    },
    process::Command,
};

#[derive(Args, Debug, Clone)]
#[group(id = "WorkspaceSpirv")]
pub struct Options {
    #[command(flatten)]
    build: clumsy_kernels_artifact::shader_build::Options,
    /// Built-in families; defaults to the complete catalogue without explicit modules.
    #[arg(long, value_enum, value_delimiter = ',', conflicts_with = "module")]
    family: Vec<Family>,
    /// Build only these exports in their own built-in families. Repeat for each export.
    #[arg(long, value_name = "FAMILY=EXPORT", value_parser = family_entry,
        conflicts_with_all = ["family", "entry", "entry_workgroup_size", "module", "manifest_path", "package"])]
    family_entry: Vec<(Family, Box<str>)>,
}

fn family_entry(value: &str) -> Result<(Family, Box<str>)> {
    let (name, export) = value.split_once('=').context("expected FAMILY=EXPORT")?;
    let family = Family::from_str(name, false).map_err(anyhow::Error::msg)?;
    ensure!(!export.is_empty(), "missing export for {name}");
    Ok((family, export.into()))
}

impl Options {
    // An empty entry list selects every export. Omit unselected donors entirely.
    fn filters(&self) -> impl Iterator<Item = (Family, Vec<String>)> + '_ {
        let families = if self.family.is_empty() {
            Family::ALL
        } else {
            &self.family
        };
        families.iter().filter_map(|&family| {
            let entries: Vec<_> = self
                .family_entry
                .iter()
                .filter(|(owner, _)| *owner == family)
                .map(|(_, entry)| entry.to_string())
                .collect();
            (self.family_entry.is_empty() || !entries.is_empty()).then_some((family, entries))
        })
    }
}

/// One family donor. Entry eligibility and workgroups come from generated
/// source registrations, including for families without shader metadata.
struct Selection {
    family: Family,
    manifest: PathBuf,
    features: Vec<String>,
    entries: Vec<String>,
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
    if options.build.build.locked {
        cargo.arg("--locked");
    }
    if options.build.build.offline {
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
    for (family, entries) in options.filters() {
        let name = family.package();
        let package = packages
            .iter()
            .find(|package| package["name"].as_str() == Some(&name))
            .with_context(|| format!("workspace has no package {name}"))?;
        let declared = &package["metadata"]["clumsy"]["spirv"];
        selections.push(Selection {
            family,
            entries,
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

pub fn build(root: &Path, options: Options) -> Result<()> {
    let common = &options.build;
    let config = &common.build;
    if !common.module.is_empty() || config.manifest_path.is_some() || config.package.is_some() {
        ensure!(
            options.family.is_empty(),
            "--family cannot be combined with an explicit manifest or package"
        );
        return clumsy_kernels_artifact::shader_build::build(root, options.build);
    }
    ensure!(
        config.name.is_none(),
        "--name requires an explicit --manifest-path; families keep their module names"
    );
    let selected = selections(root, &options)?;
    let requests = selected
        .into_iter()
        .map(|selection| {
            let name = selection.family.name();
            let mut build = config.clone();
            build.manifest_path = Some(selection.manifest);
            build.features.extend(selection.features);
            build.entry.extend(selection.entries);
            let directory = config
                .target_dir
                .clone()
                .unwrap_or_else(|| root.join("target/kernels/spirv"))
                .join(name);
            build.out_dir = Some(
                config
                    .out_dir
                    .as_ref()
                    .map(|base| base.join(name))
                    .unwrap_or_else(|| directory.join("out")),
            );
            build.target_dir = Some(directory);
            clumsy_kernels_artifact::shader_build::Request {
                name: name.into(),
                build,
            }
        })
        .collect();
    clumsy_kernels_artifact::shader_build::build_requests(root, common, requests)
}
#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use clumsy_kernels_artifact::spirv::Int64Policy;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        options: Options,
    }

    #[test]
    fn shader_exports_are_scoped_to_their_donor() {
        let args = [
            "spirv",
            "--family-entry",
            "nn=matmul",
            "--family-entry",
            "data=fill",
            "--family-entry",
            "data=copy",
        ];
        let options = Cli::try_parse_from(args).unwrap().options;
        assert_eq!(
            options.filters().collect::<Vec<_>>(),
            [
                (Family::Data, vec!["fill".to_owned(), "copy".to_owned()]),
                (Family::Nn, vec!["matmul".to_owned()]),
            ]
        );
        for flag in ["--family", "--entry", "--package", "--manifest-path"] {
            assert!(Cli::try_parse_from(args.into_iter().chain([flag, "data"])).is_err());
        }
        for selector in ["nope=foo", "data=", "data"] {
            assert!(Cli::try_parse_from(["spirv", "--family-entry", selector]).is_err());
        }
    }

    #[test]
    fn shader_cli_uses_the_shared_int64_policy() {
        assert_eq!(
            Cli::try_parse_from(["spirv"]).unwrap().options.build.build.int64,
            Int64Policy::Software
        );
        for (value, expected) in [("software", Int64Policy::Software), ("native", Int64Policy::Native)] {
            assert_eq!(
                Cli::try_parse_from(["spirv", "--int64", value])
                    .unwrap()
                    .options
                    .build
                    .build
                    .int64,
                expected
            );
        }
        assert!(Cli::try_parse_from(["spirv", "--int64", "guess"]).is_err());
    }
}
