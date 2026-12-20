//! Check the files that were published, not just the compiler's staging directory.
use super::{
    BuiltSpirv,
    member,
    pooled,
    sha256,
    tool,
};
use crate::StoredShaders;
use anyhow::{
    Context,
    Result,
    ensure,
};
use serde_json::Value;
use std::{
    fs,
    io::Read,
    process::Command,
};

pub(super) fn validator() -> Command {
    let mut command = Command::new(tool("SPIRV_VAL", "spirv-val"));
    command.args(["--target-env", "vulkan1.2"]);
    command
}

impl BuiltSpirv {
    fn check_receipt(&self, row: &Value) -> Result<()> {
        ensure!(
            row["entry"] == self.entry
                && row["workgroup_size"] == serde_json::json!(self.workgroup_size)
                && row["bindings"] == serde_json::json!(self.bindings)
                && !self.records.is_empty()
                && row["records"].as_array().is_some_and(|v| v.len() == self.records.len()),
            "receipt does not describe {}",
            self.entry
        );
        for (index, record) in self.records.iter().enumerate() {
            let item = &row["records"][index];
            let bytes = fs::read(&record.spirv).with_context(|| format!("read {}", record.spirv.display()))?;
            ensure!(
                item["requirements"] == serde_json::json!(record.requirements)
                    && item["spirv_sha256"] == sha256(&bytes),
                "receipt mismatch for {}",
                member(&self.entry, index)
            );
        }
        Ok(())
    }
}

pub(crate) fn archive(stored: &StoredShaders, entries: &[BuiltSpirv]) -> Result<()> {
    let receipt: Value = serde_json::from_slice(&fs::read(stored.receipt())?)?;
    let bytes = fs::read(&stored.path)?;
    ensure!(
        receipt["spirv_archive_sha256"] == sha256(&bytes),
        "SPIR-V archive hash mismatch"
    );
    let rows = receipt["entries"].as_array().context("missing SPIR-V entry table")?;
    ensure!(
        receipt["module"] == stored.module
            && receipt["profile"] == stored.profile
            && !entries.is_empty()
            && rows.len() == entries.len(),
        "wrong SPIR-V module, profile or entry count"
    );

    // Publication orders entries by name and records by preference. Walk the archive
    // once, retaining only one decompressed member even for large families.
    let mut ordered: Vec<_> = entries.iter().collect();
    ordered.sort_unstable_by_key(|entry| &entry.entry);
    let mut decoder = libzstd::stream::read::Decoder::new(&bytes[..])?;
    decoder.window_log_max(27)?;
    let mut tar = tar::Archive::new(decoder);
    let mut members = tar.entries()?;
    let mut data = Vec::new();
    for (entry, row) in ordered.into_iter().zip(rows) {
        entry.check_receipt(row)?;
        for index in 0..entry.records.len() {
            let name = member(&entry.entry, index);
            let mut file = members.next().with_context(|| format!("missing {name}"))??;
            ensure!(
                file.header().entry_type().is_file() && file.path_bytes() == name.as_bytes(),
                "expected {name} in SPIR-V archive"
            );
            data.clear();
            file.read_to_end(&mut data)?;
            ensure!(
                row["records"][index]["spirv_sha256"] == sha256(&data),
                "archive mismatch for {name}"
            );
        }
    }
    ensure!(members.next().is_none(), "unexpected trailing SPIR-V member");
    Ok(())
}

// The member and the loose file must match the same receipt digest. Use the
// loose paths for parallel validation without extracting a second store.
fn validate(entries: &[BuiltSpirv], jobs: usize) -> Result<usize> {
    let records: Vec<_> = entries.iter().flat_map(|entry| &entry.records).collect();
    for result in pooled(jobs, &records, |record| -> Result<()> {
        let output = validator()
            .arg(&record.spirv)
            .output()
            .with_context(|| format!("start spirv-val for {}", record.spirv.display()))?;
        ensure!(
            output.status.success(),
            "spirv-val rejected {} ({}): {}",
            record.spirv.display(),
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }) {
        result?;
    }
    Ok(records.len())
}

pub(crate) fn published(stored: &StoredShaders, entries: &[BuiltSpirv], jobs: usize) -> Result<()> {
    let count = archive(stored, entries)
        .and_then(|()| validate(entries, jobs))
        .with_context(|| format!("verify {}", stored.path.display()))?;
    eprintln!(
        "SPIRV_VERIFY_PASS {} entries={} records={count}",
        stored.module,
        entries.len()
    );
    Ok(())
}

pub(super) fn loose(entries: &[BuiltSpirv], jobs: usize) -> Result<()> {
    for entry in entries {
        let row = fs::read(&entry.receipt).with_context(|| format!("read {}", entry.receipt.display()))?;
        entry.check_receipt(
            &serde_json::from_slice(&row).with_context(|| format!("decode {}", entry.receipt.display()))?,
        )?;
    }
    let count = validate(entries, jobs)?;
    eprintln!("SPIRV_VERIFY_PASS entries={} records={count}", entries.len());
    Ok(())
}
