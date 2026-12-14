//! Setup-once fixture recipes belong to their consuming crates, not the test runner.
use anyhow::{
    Context,
    Result,
    ensure,
};
use std::{
    path::Path,
    process::Command,
};

pub fn run(root: &Path) -> Result<()> {
    let local = root.join(".venv-test-references/bin/python");
    let python = std::env::var_os("CLUMSY_TEST_PYTHON").unwrap_or_else(|| {
        if local.is_file() {
            local.into_os_string()
        } else {
            "python3".into()
        }
    });
    for package in ["clumsy-compute", "clumsy-nn", "clumsy-tensor", "clumsy-transformer"] {
        let script = root.join(package).join("tests/fixture.py");
        let status = Command::new(&python)
            .current_dir(root)
            .arg(&script)
            .status()
            .with_context(|| {
                format!(
                    "run {} with {python:?}; see docs/src/development/testing.md#generated-binary-fixtures",
                    script.display()
                )
            })?;
        ensure!(status.success(), "fixture setup failed: {}", script.display());
    }
    Ok(())
}
