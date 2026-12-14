//! Private command and publication mechanics shared by author-side tools.
use anyhow::{
    Context,
    Result,
    ensure,
};
use std::{
    ffi::OsString,
    fs,
    path::Path,
    process::{
        Command,
        Output,
    },
};

pub(crate) fn tool(name: &str, fallback: &str) -> OsString {
    std::env::var_os(name).unwrap_or_else(|| fallback.into())
}

pub(crate) fn capture(command: &mut Command, directory: &Path, label: &str) -> Result<Output> {
    eprintln!("{label}: {command:?}");
    let output = command.output().with_context(|| format!("start {label}"))?;
    fs::write(directory.join(format!("{label}.stdout")), &output.stdout)?;
    fs::write(directory.join(format!("{label}.stderr")), &output.stderr)?;
    ensure!(
        output.status.success(),
        "{label} failed ({}):\n{}\n{}",
        output.status,
        clumsy_simd::utf8::from_utf8_lossy(&output.stderr),
        clumsy_simd::utf8::from_utf8_lossy(&output.stdout)
    );
    Ok(output)
}

/// Rename a complete file into place; failure leaves the destination intact.
/// Images and their receipts are individually atomic, not one transaction.
pub(crate) fn publish(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let parent = path.parent().context("output needs a parent directory")?;
    fs::create_dir_all(parent)?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let temporary = path.with_extension(format!("{}.{}.tmp", std::process::id(), nonce));
    // Establish ownership before cleanup can remove this directory entry.
    let mut file = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temporary)
        .with_context(|| format!("stage {}", path.display()))?;
    let result = (|| {
        file.write_all(bytes)?;
        drop(file);
        fs::rename(&temporary, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result.with_context(|| format!("publish {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn publication_replaces_complete_files_and_cleans_only_its_failed_stage() {
        let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("toolchain-publish-test-{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let path = directory.join("image.bin");
        fs::write(&path, b"old").unwrap();
        publish(&path, b"new complete image").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"new complete image");
        let blocked = directory.join("blocked.bin");
        fs::create_dir(&blocked).unwrap();
        fs::write(blocked.join("keep"), b"original destination").unwrap();
        let unrelated = directory.join("another-writer.tmp");
        fs::write(&unrelated, b"in progress").unwrap();
        assert!(publish(&blocked, b"replacement").is_err());
        assert_eq!(fs::read(blocked.join("keep")).unwrap(), b"original destination");
        assert_eq!(fs::read(&unrelated).unwrap(), b"in progress");
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 3);
        fs::remove_dir_all(directory).unwrap();
    }
}
