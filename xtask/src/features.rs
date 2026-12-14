//! Check the hand-maintained selection features against their source tables.
use crate::{
    Family,
    tool,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clap::Args;
use serde_json::Value;
use std::{
    collections::{
        BTreeMap,
        BTreeSet,
    },
    path::Path,
    process::Command,
};

mod source;

const POINTWISE: [&str; 3] = ["unary", "binary", "ternary"];

#[derive(Args, Debug)]
pub(crate) struct Options {
    /// Check declarations and forwarding without generating features or building images.
    #[arg(long)]
    check: bool,
}

pub(crate) fn run(root: &Path, options: Options) -> Result<()> {
    ensure!(
        options.check,
        "features requires --check; feature generation is not supported"
    );
    // Read manifests at execution time, including workspace dependency renames.
    let output = Command::new(tool("CARGO", "cargo"))
        .current_dir(root)
        .args(["-Zbindeps", "metadata", "--no-deps", "--format-version=1", "--locked"])
        .output()
        .context("run cargo metadata for selection features")?;
    ensure!(
        output.status.success(),
        "cargo metadata failed: {}",
        clumsy_simd::utf8::from_utf8_lossy(&output.stderr)
    );
    let metadata: Value = serde_json::from_slice(&output.stdout).context("parse cargo metadata")?;
    let tables = source::read(root)?;
    let rows = check(&metadata, &tables)?;
    println!(
        "Selection features match source tables: {rows} kernel/dtype declarations, {} family selectors.",
        Family::ALL.len()
    );
    Ok(())
}

struct Package<'a> {
    metadata: &'a Value,
    path: &'a str,
    features: BTreeMap<String, Vec<String>>,
}

impl<'a> Package<'a> {
    fn read(metadata: &'a Value, name: &str) -> Result<Self> {
        let matches: Vec<_> = metadata["packages"]
            .as_array()
            .context("Cargo metadata has no packages")?
            .iter()
            .filter(|p| p["name"].as_str() == Some(name))
            .collect();
        ensure!(
            matches.len() == 1,
            "expected one workspace package {name}, found {}",
            matches.len()
        );
        let metadata = matches[0];
        let path = metadata["manifest_path"]
            .as_str()
            .context("package has no manifest path")?;
        let features = metadata["features"]
            .as_object()
            .with_context(|| format!("{path}: no feature map"))?
            .iter()
            .map(|(name, values)| {
                let values = values
                    .as_array()
                    .with_context(|| format!("{path}: feature {name} is not an array"))?
                    .iter()
                    .map(|v| v.as_str().map(str::to_owned).context("feature target is not a string"))
                    .collect::<Result<_>>()?;
                Ok((name.clone(), values))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            metadata,
            path,
            features,
        })
    }

    fn alias(&self, package: &str) -> Result<String> {
        let matches: Vec<_> = self.metadata["dependencies"]
            .as_array()
            .with_context(|| format!("{}: no dependencies", self.path))?
            .iter()
            .filter(|d| d["name"].as_str() == Some(package) && d["kind"].as_str() == Some("build"))
            .collect();
        ensure!(
            matches.len() == 1 && matches[0]["optional"].as_bool() == Some(true),
            "{}: expected one optional build dependency on {package}",
            self.path
        );
        Ok(matches[0]["rename"].as_str().unwrap_or(package).to_owned())
    }

    fn names(&self, prefix: &str) -> BTreeSet<String> {
        self.features
            .keys()
            .filter(|name| name.starts_with(prefix))
            .cloned()
            .collect()
    }

    fn names_match(&self, prefix: &str, expected: &BTreeSet<String>) -> Result<()> {
        let actual = self.names(prefix);
        ensure!(
            actual == *expected,
            "{}: {prefix} declarations disagree with the selection tables; missing [{}]; extra [{}]",
            self.path,
            expected.difference(&actual).cloned().collect::<Vec<_>>().join(", "),
            actual.difference(expected).cloned().collect::<Vec<_>>().join(", ")
        );
        Ok(())
    }

    fn feature(&self, name: &str, expected: &[String]) -> Result<()> {
        let actual = self
            .features
            .get(name)
            .with_context(|| format!("{}: missing feature {name}", self.path))?;
        let actual_set: BTreeSet<_> = actual.iter().collect();
        let expected_set: BTreeSet<_> = expected.iter().collect();
        ensure!(
            actual.len() == expected.len() && actual_set == expected_set,
            "{}: {name} must enable [{}], found [{}]",
            self.path,
            expected.join(", "),
            actual.join(", ")
        );
        Ok(())
    }
}

fn check(metadata: &Value, tables: &BTreeMap<String, source::Coverage>) -> Result<usize> {
    let carrier = Package::read(metadata, "clumsy-kernels-builtin")?;
    let facade = Package::read(metadata, "clumsy-kernels")?;
    let carrier_alias = facade.alias("clumsy-kernels-builtin")?;
    let leaves = POINTWISE
        .iter()
        .map(|family| Package::read(metadata, &format!("clumsy-kernels-{family}")))
        .collect::<Result<Vec<_>>>()?;
    let mut forwarded = BTreeMap::<String, Vec<String>>::new();
    let mut advertised_dtypes = BTreeSet::new();
    let mut aliases = Vec::new();
    let mut rows = 0;
    for (family, leaf) in POINTWISE.iter().zip(&leaves) {
        let coverage = tables
            .get(*family)
            .with_context(|| format!("missing {family} selection tables"))?;
        ensure!(
            !coverage.kernels.is_empty(),
            "{family}: no operation selectors found in source"
        );
        leaf.names_match("kernel-", &coverage.kernels)?;
        for sentinel in ["selected-kernels", "selected-dtypes", "all-kernels", "all-dtypes"] {
            leaf.feature(sentinel, &[])?;
        }
        let alias = carrier.alias(&format!("clumsy-kernels-{family}"))?;
        for feature in &coverage.kernels {
            leaf.feature(feature, &["selected-kernels".into()])?;
            forwarded
                .entry(feature.clone())
                .or_default()
                .push(format!("{alias}/{feature}"));
        }
        let dtypes = leaf.names("dtype-");
        ensure!(
            coverage.dtypes.is_subset(&dtypes),
            "{}: missing dtype selectors used by source tables [{}]",
            leaf.path,
            coverage
                .dtypes
                .difference(&dtypes)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        );
        // An advertised dtype may intentionally have no entry in this family.
        for dtype in &dtypes {
            leaf.feature(dtype, &["selected-dtypes".into()])?;
        }
        rows += coverage.kernels.len() + dtypes.len();
        advertised_dtypes.extend(dtypes);
        aliases.push(alias);
    }
    for family in Family::ALL {
        let feature = format!("kernel-{}", family.name());
        ensure!(
            !forwarded.contains_key(&feature),
            "{feature}: operation and whole-family selectors collide"
        );
        let alias = carrier.alias(&family.package())?;
        forwarded.insert(
            feature,
            if POINTWISE.contains(&family.name()) {
                vec![format!("dep:{alias}"), format!("{alias}/all-kernels")]
            } else {
                vec![format!("dep:{alias}")]
            },
        );
    }
    let kernels = forwarded.keys().cloned().collect();
    carrier.names_match("kernel-", &kernels)?;
    facade.names_match("kernel-", &kernels)?;
    for (feature, targets) in &forwarded {
        carrier.feature(feature, targets)?;
        let mut expected = vec![format!("{carrier_alias}?/{feature}")];
        if feature == "kernel-ggml" {
            expected.push("ggml".into());
        }
        facade.feature(feature, &expected)?;
    }
    carrier.names_match("dtype-", &advertised_dtypes)?;
    facade.names_match("dtype-", &advertised_dtypes)?;
    for dtype in &advertised_dtypes {
        // Weak forwarding must name an existing feature even for unused dtypes.
        for leaf in &leaves {
            leaf.feature(dtype, &["selected-dtypes".into()])?;
        }
        carrier.feature(
            dtype,
            &aliases
                .iter()
                .map(|alias| format!("{alias}?/{dtype}"))
                .collect::<Vec<_>>(),
        )?;
        facade.feature(dtype, &[format!("{carrier_alias}?/{dtype}")])?;
    }
    carrier.feature(
        "all-dtypes",
        &aliases
            .iter()
            .map(|alias| format!("{alias}?/all-dtypes"))
            .collect::<Vec<_>>(),
    )?;
    let built_in = facade
        .features
        .get("built-in")
        .with_context(|| format!("{}: missing feature built-in", facade.path))?;
    let all_dtypes: Vec<_> = built_in
        .iter()
        .filter(|target| target.ends_with("/all-dtypes"))
        .cloned()
        .collect();
    ensure!(
        all_dtypes == [format!("{carrier_alias}?/all-dtypes")],
        "{}: built-in must forward all-dtypes weakly to {carrier_alias}, found [{}]",
        facade.path,
        all_dtypes.join(", ")
    );
    rows += 2 * (forwarded.len() + advertised_dtypes.len());
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fixture() -> (Value, BTreeMap<String, source::Coverage>) {
        let mut packages = Vec::new();
        let mut tables = BTreeMap::new();
        let mut carrier = json!({"name":"clumsy-kernels-builtin","manifest_path":"builtin/Cargo.toml","features":{},"dependencies":[]});
        let mut facade = json!({
            "name":"clumsy-kernels","manifest_path":"facade/Cargo.toml",
            "features":{"built-in":["images?/all-dtypes"]},
            "dependencies":[{"name":"clumsy-kernels-builtin","rename":"images","kind":"build","optional":true}]
        });
        for (index, family) in POINTWISE.iter().enumerate() {
            let operation = format!("kernel-operation-{index}");
            let mut features = json!({
                "selected-kernels":[],"selected-dtypes":[],"all-kernels":[],"all-dtypes":[],
                "dtype-f32":["selected-dtypes"],"dtype-unused":["selected-dtypes"]
            });
            features[&operation] = json!(["selected-kernels"]);
            packages.push(json!({
                "name":format!("clumsy-kernels-{family}"),"manifest_path":format!("{family}/Cargo.toml"),
                "features":features,"dependencies":[]
            }));
            tables.insert(
                (*family).into(),
                source::Coverage {
                    kernels: [operation.clone()].into(),
                    dtypes: ["dtype-f32".into()].into(),
                },
            );
            carrier["features"][&operation] = json!([format!("artifact_{family}/{operation}")]);
            facade["features"][&operation] = json!([format!("images?/{operation}")]);
        }
        for family in Family::ALL {
            let alias = format!("artifact_{}", family.name());
            carrier["dependencies"].as_array_mut().unwrap().push(json!({
                "name":family.package(),"rename":alias,"kind":"build","optional":true
            }));
            let feature = format!("kernel-{}", family.name());
            carrier["features"][&feature] = json!(if POINTWISE.contains(&family.name()) {
                vec![format!("dep:{alias}"), format!("{alias}/all-kernels")]
            } else {
                vec![format!("dep:{alias}")]
            });
            let mut targets = vec![format!("images?/{feature}")];
            if family.name() == "ggml" {
                targets.push("ggml".into());
            }
            facade["features"][&feature] = json!(targets);
        }
        for dtype in ["dtype-f32", "dtype-unused", "all-dtypes"] {
            carrier["features"][dtype] = json!(POINTWISE.map(|family| format!("artifact_{family}?/{dtype}")));
            if dtype != "all-dtypes" {
                facade["features"][dtype] = json!([format!("images?/{dtype}")]);
            }
        }
        packages.extend([carrier, facade]);
        (json!({"packages":packages}), tables)
    }

    #[test]
    fn renamed_dependencies_and_unused_dtypes_are_valid() {
        let (metadata, tables) = fixture();
        assert!(check(&metadata, &tables).is_ok());
    }

    #[test]
    fn missing_and_extra_operations_fail() {
        for remove in [false, true] {
            let (mut metadata, tables) = fixture();
            let features = metadata["packages"][0]["features"].as_object_mut().unwrap();
            if remove {
                features.remove("kernel-operation-0");
            } else {
                features.insert("kernel-stale".into(), json!(["selected-kernels"]));
            }
            let error = check(&metadata, &tables).unwrap_err().to_string();
            assert!(
                error.contains(if remove {
                    "missing [kernel-operation-0]"
                } else {
                    "extra [kernel-stale]"
                }),
                "{error}"
            );
        }
    }

    #[test]
    fn forwarding_must_preserve_owner_and_activation() {
        for (package, feature, wrong) in [
            (3, "kernel-operation-0", "artifact_binary/kernel-operation-0"),
            (3, "kernel-operation-0", "artifact_unary?/kernel-operation-0"),
            (4, "kernel-operation-0", "images/kernel-operation-0"),
            (3, "dtype-f32", "artifact_unary/dtype-f32"),
            (3, "kernel-data", "artifact_data/all-kernels"),
            (4, "kernel-ggml", "images?/kernel-ggml"),
            (4, "built-in", "images/all-dtypes"),
        ] {
            let (mut metadata, tables) = fixture();
            metadata["packages"][package]["features"][feature] = json!([wrong]);
            let error = check(&metadata, &tables).unwrap_err().to_string();
            assert!(error.contains(feature), "{error}");
        }
    }

    #[test]
    fn sentinel_and_dtype_contracts_are_checked() {
        for feature in ["selected-kernels", "all-dtypes", "dtype-f32", "dtype-unused"] {
            let (mut metadata, tables) = fixture();
            metadata["packages"][0]["features"]
                .as_object_mut()
                .unwrap()
                .remove(feature);
            let error = check(&metadata, &tables).unwrap_err().to_string();
            assert!(error.contains(feature), "{error}");
        }
        let (mut metadata, tables) = fixture();
        metadata["packages"][0]["features"]["kernel-operation-0"] = json!(["selected-kernels", "all-kernels"]);
        assert!(
            check(&metadata, &tables)
                .unwrap_err()
                .to_string()
                .contains("kernel-operation-0")
        );
    }
}
