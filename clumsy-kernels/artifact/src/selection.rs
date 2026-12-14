//! Resolved package features describe which exports a device crate selected.
use std::collections::BTreeSet;

/// Record Cargo's exact activated feature names for `device_runtime!` in the
/// exporting package. Call this from that package's `build.rs`; dependency
/// features belong to their own packages and are not reconstructed here.
pub fn emit_package_features() {
    let features = std::env::var("CARGO_CFG_FEATURE").expect("Cargo's exact activated package feature names");
    println!("cargo::rustc-env=CLUMSY_IMAGE_PACKAGE_FEATURES={features}");
}

/// Check whether an image's export selection covers the embedding request.
/// Both inputs are comma-separated, resolved device-package feature inventories.
/// Kernel and dtype axes are independent: absence of `selected-*`, or presence
/// of `all-*`, means unrestricted on that axis. Other features are ignored
/// except `ggml`, which adds entries to the NN and GGML families.
///
/// An unrecorded inventory is an error for this known-image embedding check.
/// A recorded empty inventory selects all operations and dtypes. The actual
/// executable's entry table remains authoritative for individual kernels.
pub fn check_package_selection(recorded: Option<&str>, required: &str) -> Result<(), String> {
    let recorded = recorded.ok_or("image does not record its package features")?;
    let features = |text: &str| {
        text.split(',')
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect::<BTreeSet<_>>()
    };
    let image = features(recorded);
    let host = features(required);
    for (selected, all, prefix, axis) in [
        ("selected-kernels", "all-kernels", "kernel-", "kernel"),
        ("selected-dtypes", "all-dtypes", "dtype-", "dtype"),
    ] {
        let unrestricted = |set: &BTreeSet<String>| !set.contains(selected) || set.contains(all);
        if unrestricted(&image) {
            continue;
        }
        if unrestricted(&host) {
            return Err(format!(
                "image restricts {axis} exports, but the host requires all {axis} exports"
            ));
        }
        if let Some(missing) = host
            .iter()
            .find(|name| name.starts_with(prefix) && !image.contains(*name))
        {
            return Err(format!("image package selection is missing {missing}"));
        }
    }
    if host.contains("ggml") && !image.contains("ggml") {
        return Err("image package selection is missing ggml".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::check_package_selection as check;

    #[test]
    fn recorded_empty_is_unrestricted_but_absence_is_unknown() {
        assert!(check(None, "").unwrap_err().contains("does not record"));
        assert_eq!(check(Some(""), ""), Ok(()));
        assert_eq!(
            check(Some(""), "selected-kernels,kernel-add,selected-dtypes,dtype-f32"),
            Ok(())
        );
        assert!(
            check(Some("selected-kernels,kernel-add"), "")
                .unwrap_err()
                .contains("all kernel")
        );
        assert!(
            check(Some("selected-dtypes,dtype-f32"), "")
                .unwrap_err()
                .contains("all dtype")
        );
    }

    #[test]
    fn independent_axes_cover_subsets_and_all_overrides_selection() {
        let selected = "selected-kernels,kernel-add,kernel-mul,selected-dtypes,dtype-f32,dtype-f64";
        assert_eq!(
            check(Some(selected), "selected-kernels,kernel-add,selected-dtypes,dtype-f32"),
            Ok(())
        );
        assert!(
            check(Some(selected), "selected-kernels,kernel-sub,selected-dtypes,dtype-f32")
                .unwrap_err()
                .contains("kernel-sub")
        );
        assert!(
            check(Some(selected), "selected-kernels,kernel-add,selected-dtypes,dtype-f16")
                .unwrap_err()
                .contains("dtype-f16")
        );
        assert!(
            check(Some(selected), "selected-kernels,kernel-add")
                .unwrap_err()
                .contains("all dtype")
        );
        assert!(
            check(Some(selected), "selected-dtypes,dtype-f32")
                .unwrap_err()
                .contains("all kernel")
        );
        assert_eq!(
            check(Some("selected-kernels,all-kernels,selected-dtypes,all-dtypes"), ""),
            Ok(())
        );
        assert!(check(Some(selected), "selected-kernels,all-kernels,selected-dtypes,dtype-f32").is_err());
    }

    #[test]
    fn resolved_features_preserve_spelling_and_ggml_requirements() {
        let image = "selection-alias,selected-kernels,kernel-add,selected-dtypes,dtype-F32,ggml";
        assert_eq!(
            check(
                Some(image),
                "ggml,selected-dtypes,dtype-F32,selected-kernels,kernel-add,kernel-add"
            ),
            Ok(())
        );
        assert!(
            check(Some(image), "selected-kernels,kernel-add,selected-dtypes,dtype-f32")
                .unwrap_err()
                .contains("dtype-f32")
        );
        assert!(check(Some("ggml-alias"), "ggml").unwrap_err().contains("missing ggml"));
        assert_eq!(check(Some("ggml-alias,ggml"), "ggml"), Ok(()));
        assert_eq!(check(Some("ggml"), "std,strict-math,unrelated-feature"), Ok(()));
    }
}
