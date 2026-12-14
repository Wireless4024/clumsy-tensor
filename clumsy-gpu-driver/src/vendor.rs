//! Runtime selection generated from the same SDK record as header generation.
use alloc::{
    format,
    string::String,
};
use std::{
    env,
    fs,
    path::{
        Path,
        PathBuf,
    },
};
include!(concat!(env!("OUT_DIR"), "/vendor_libraries.rs"));

pub(crate) fn library(variable: &str) -> Option<Result<PathBuf, String>> {
    let &(_, root, identity, relative, label) = LIBRARIES.iter().find(|row| row.0 == variable)?;
    Some((|| {
        let root = if let Some(value) = env::var_os("CLUMSY_VENDOR_ROOT") {
            if value.is_empty() {
                return Err("CLUMSY_VENDOR_ROOT is empty; unset it or supply the relocated cache root".into());
            }
            if identity.is_empty() {
                return Err("CLUMSY_VENDOR_ROOT requires a managed bundle; this component was built against an explicit SDK. Use its exact CLUMSY_*_LIBRARY override".into());
            }
            let root = PathBuf::from(value);
            if !root.is_absolute() {
                return Err("CLUMSY_VENDOR_ROOT must be an absolute bundle root".into());
            }
            root
        } else {
            PathBuf::from(root)
        };
        if !identity.is_empty() {
            let marker = root.join("bundles").join(identity).join("identity");
            let found=fs::read_to_string(&marker).map_err(|e|format!("{label}: bundle identity missing at {}: {e}. Prefetch this bundle or set CLUMSY_VENDOR_ROOT to its relocated root",marker.display()))?;
            if found != identity {
                return Err(format!("{label}: bundle identity mismatch at {}", marker.display()));
            }
        }
        let path = root.join(Path::new(relative));
        if !path.is_file() {
            return Err(format!(
                "{label}: selected runtime is missing: {}. Restore this bundle or use {variable} for an explicit compatible runtime; no system fallback was attempted",
                path.display()
            ));
        }
        Ok(path)
    })())
}
