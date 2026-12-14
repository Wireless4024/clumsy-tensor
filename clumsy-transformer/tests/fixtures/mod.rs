//! Runtime-only fixtures prepared once by tests/fixture.py.
#![allow(dead_code)] // Individual test targets use different readers from this module.

pub fn fixture(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/generated")
        .join(name)
}

pub fn read(name: &str) -> std::io::Result<Vec<u8>> {
    std::fs::read(fixture(name))
        .map_err(|error| std::io::Error::new(error.kind(), format!("{name}: {error}; run cargo xtask fixture first")))
}

pub fn json<T: serde::de::DeserializeOwned>(name: &str) -> anyhow::Result<T> {
    Ok(serde_json::from_slice(&read(name)?)?)
}

pub fn archive(name: &str) -> anyhow::Result<clumsy_nn::SourceArchive<'static>> {
    Ok(clumsy_nn::SourceArchive::from_bytes(&read(name)?)?.into_owned())
}
