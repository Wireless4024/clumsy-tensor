//! Package-owned authoring policy, read from Cargo's metadata JSON.
use anyhow::{
    Context,
    Result,
    ensure,
};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeSet;

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, rename_all = "kebab-case", deny_unknown_fields)]
pub struct ImageMetadata {
    pub module: Option<String>,
    pub flat_work_group_size: Option<u32>,
    /// The package's feature that enables device panic messages; not an enable switch.
    pub panic_messages: Option<String>,
    pub unroll_threshold_private: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImagePolicy {
    pub module: String,
    pub flat_work_group_size: Option<u32>,
    pub unroll_threshold_private: Option<u32>,
}

impl ImageMetadata {
    pub fn from_package(package: &Value) -> Result<Self> {
        let name = package["name"].as_str().context("Cargo package name")?;
        let Some(clumsy) = package["metadata"].get("clumsy") else {
            return Ok(Self::default());
        };
        let clumsy = clumsy
            .as_object()
            .with_context(|| format!("{name}: package.metadata.clumsy must be a table"))?;
        let Some(image) = clumsy.get("image") else {
            return Ok(Self::default());
        };
        ensure!(
            image.is_object(),
            "{name}: package.metadata.clumsy.image must be a table"
        );
        let metadata: Self =
            serde_json::from_value(image.clone()).with_context(|| format!("{name}: package.metadata.clumsy.image"))?;
        if let Some(module) = &metadata.module {
            crate::validate_module_name(module).map_err(anyhow::Error::msg)?;
        }
        if let Some(feature) = &metadata.panic_messages {
            ensure!(
                package["features"].get(feature).is_some(),
                "{name}: panic-messages must name a declared local feature, got {feature:?}"
            );
        }
        Ok(metadata)
    }

    pub fn resolve(
        &self,
        package: &str,
        module: Option<&str>,
        bound: Option<u32>,
        unroll: Option<u32>,
        default_bound: Option<u32>,
        plugin: bool,
    ) -> Result<ImagePolicy> {
        let module = module.or(self.module.as_deref()).unwrap_or(package);
        crate::validate_module_name(module).map_err(anyhow::Error::msg)?;
        ensure!(
            plugin || bound.is_none_or(|n| n == 0),
            "--flat-work-group-size requires --plugin require"
        );
        let bound = if plugin {
            bound.or(self.flat_work_group_size).or(default_bound)
        } else {
            None
        };
        ensure!(bound.is_none_or(|n| n <= 1024), "maximum workgroup exceeds 1024 lanes");
        Ok(ImagePolicy {
            module: module.into(),
            flat_work_group_size: bound.filter(|&n| n != 0),
            unroll_threshold_private: unroll.or(self.unroll_threshold_private).filter(|&n| n != 0),
        })
    }

    /// Follow local aliases and dependency features forwarded by the declared panic switch.
    /// Selecting any of those forwarded features permits the reporting panic handler,
    /// even when Cargo enables it directly instead of through the local switch.
    /// This selects compiler policy; emitted feature inventories still come from Cargo.
    pub fn panic_enabled(&self, package: &Value, requested: &[String]) -> bool {
        let Some(panic) = self.panic_messages.as_deref() else {
            return false;
        };
        let requested = expand_features(package, requested.iter().map(String::as_str));
        requested.contains(panic)
            || expand_features(package, [panic])
                .iter()
                .filter_map(|f| dependency_feature(f))
                .any(|edge| {
                    requested
                        .iter()
                        .filter_map(|f| dependency_feature(f))
                        .any(|requested| requested == edge)
                })
    }
}

fn dependency_feature(feature: &str) -> Option<(&str, &str)> {
    let (dependency, feature) = feature.split_once('/')?;
    Some((dependency.trim_end_matches('?'), feature))
}

fn expand_features<'a>(package: &'a Value, requested: impl IntoIterator<Item = &'a str>) -> BTreeSet<&'a str> {
    let mut pending: Vec<_> = requested.into_iter().collect();
    let mut seen = BTreeSet::new();
    while let Some(feature) = pending.pop() {
        let feature = match feature.split_once('/') {
            Some((owner, feature)) if package["name"].as_str() == Some(owner) => feature,
            _ => feature,
        };
        if seen.insert(feature)
            && let Some(edges) = package["features"][feature].as_array()
        {
            pending.extend(edges.iter().filter_map(Value::as_str));
        }
    }
    seen
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn package(image: Value) -> Value {
        json!({"name":"custom","metadata":{"unrelated":{"free":true},"clumsy":{"image":image}},
            "features":{"verbose":[],"alias":["cycle","verbose"],"cycle":["alias"]}})
    }
    #[test]
    fn schema_is_strict_only_inside_image_metadata() {
        assert!(ImageMetadata::from_package(&json!({"name":"empty","metadata":null})).is_ok());
        assert!(ImageMetadata::from_package(&json!({"name":"empty","metadata":{"another":{"anything":1}}})).is_ok());
        for image in [
            json!({"typo":1}),
            json!({"flat-work-group-size":"256"}),
            json!({"panic-messages":true}),
            json!({"panic-messages":"missing"}),
            json!({"module":"../bad"}),
            json!([]),
            Value::Null,
        ] {
            assert!(ImageMetadata::from_package(&package(image.clone())).is_err(), "{image}");
        }
    }
    #[test]
    fn explicit_zero_suppresses_metadata_and_frontend_defaults() {
        let metadata = ImageMetadata::from_package(&package(json!({"module":"renamed","flat-work-group-size":1024,"unroll-threshold-private":300,"panic-messages":"verbose"}))).unwrap();
        assert_eq!(
            metadata.resolve("custom", None, None, None, Some(256), true).unwrap(),
            ImagePolicy {
                module: "renamed".into(),
                flat_work_group_size: Some(1024),
                unroll_threshold_private: Some(300)
            }
        );
        assert_eq!(
            metadata
                .resolve("custom", Some("override"), Some(0), Some(0), Some(256), true)
                .unwrap(),
            ImagePolicy {
                module: "override".into(),
                flat_work_group_size: None,
                unroll_threshold_private: None
            }
        );
        assert!(metadata.resolve("custom", None, Some(2048), None, None, true).is_err());
        let empty = ImageMetadata::default();
        assert_eq!(
            empty
                .resolve("custom", None, None, None, Some(256), true)
                .unwrap()
                .flat_work_group_size,
            Some(256)
        );
        assert_eq!(
            empty
                .resolve("custom", None, None, None, None, true)
                .unwrap()
                .flat_work_group_size,
            None
        );
        assert_eq!(
            metadata
                .resolve("custom", None, None, None, Some(256), false)
                .unwrap()
                .flat_work_group_size,
            None
        );
        assert!(
            metadata
                .resolve("custom", None, Some(0), None, Some(256), false)
                .is_ok()
        );
        assert!(
            metadata
                .resolve("custom", None, Some(256), None, Some(256), false)
                .is_err()
        );
    }
    #[test]
    fn panic_switches_follow_local_aliases_without_suffix_guessing() {
        let package = package(json!({"panic-messages":"verbose"}));
        let metadata = ImageMetadata::from_package(&package).unwrap();
        for feature in ["verbose", "alias", "custom/alias"] {
            assert!(metadata.panic_enabled(&package, &[feature.into()]));
        }
        assert!(!metadata.panic_enabled(&package, &["other/verbose".into(), "panic-messages".into()]));
        assert!(!ImageMetadata::default().panic_enabled(&package, &["verbose".into()]));
    }
    #[test]
    fn directly_requested_forwarded_features_keep_the_panic_compiler_policy() {
        let mut package = package(json!({"panic-messages":"verbose"}));
        package["features"]["verbose"] = json!(["forward"]);
        package["features"]["forward"] = json!(["runtime/reporting"]);
        package["features"]["debug"] = json!(["runtime/reporting"]);
        let metadata = ImageMetadata::from_package(&package).unwrap();
        for feature in ["runtime/reporting", "debug", "custom/debug"] {
            assert!(metadata.panic_enabled(&package, &[feature.into()]));
        }
        assert!(!metadata.panic_enabled(&package, &["other/reporting".into(), "runtime/panic-messages".into()]));
        package["features"]["forward"] = json!(["runtime?/reporting"]);
        assert!(metadata.panic_enabled(&package, &["runtime/reporting".into()]));
    }
}
