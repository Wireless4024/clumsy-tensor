//! Inference reuses the transformer-owned fixture setup.

pub fn fixture(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../clumsy-transformer/tests/fixtures/generated")
        .join(name)
}
