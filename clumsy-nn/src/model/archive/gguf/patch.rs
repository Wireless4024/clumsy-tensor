//! Offline, same-layout GGUF patching. No headers or quantized blocks are synthesized.
use super::{
    GgufArchive,
    MetadataValue,
};
use crate::{
    Result,
    SourceArchive,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_runtime::fs::{
    File as ArchiveFile,
    OpenOptions,
};
use std::{
    fs::{
        self,
        File,
    },
    io::{
        self,
        Seek,
        SeekFrom,
        Write,
    },
    path::{
        Path,
        PathBuf,
    },
};

impl GgufArchive<'static> {
    /// Write a new monolithic GGUF using a trainable-only QAT export. The base and
    /// replacement files must remain immutable. Publish only a complete result,
    /// never overwriting an existing output.
    pub async fn write_patched(base: &Path, replacements: &Path, output: &Path) -> Result<usize> {
        ensure!(!output.try_exists()?, "GGUF output already exists");
        let mut original = File::open(base)?;
        ensure!(original.metadata()?.is_file(), "GGUF base must be a regular file");
        let (pending, file) = Pending::create(output).await?;
        io::copy(&mut original, &mut file.try_clone_std().await?)?;
        let count = patch(file, replacements).await?;
        fs::hard_link(&pending.0, output).context("publish completed GGUF without overwriting")?;
        Ok(count)
    }

    /// Overwrite selected packed tensor ranges of an offline monolithic GGUF.
    /// Verify the base and every descriptor before the first write. An I/O failure
    /// or interruption after writing begins can leave a partial update; keep a
    /// backup and do not use this on an archive open for inference or training.
    pub async fn patch_in_place(base: &Path, replacements: &Path) -> Result<usize> {
        let file = OpenOptions::new().read(true).write(true).open(base).await?;
        let lock = file.try_clone_std().await?;
        lock.try_lock().context("lock GGUF for offline patching")?;
        patch(file, replacements).await
    }
}

async fn patch(opened: ArchiveFile, replacements: &Path) -> Result<usize> {
    // Validate the same open file that will be written, not a second pathname lookup.
    let mut file = opened.try_clone_std().await?;
    let archive = GgufArchive::from_file(opened).await?;
    ensure!(
        matches!(
            archive.metadata().get("split.count"),
            None | Some(MetadataValue::U16(1))
        ),
        "patching split GGUF files is not supported"
    );
    let base = archive.into_inference_weight_source()?;
    let mut updates = SourceArchive::open(replacements).await?;
    let (layout, _) = base.validate_replacements(&updates).await?;
    updates.check_generation().await?;
    let mut buffer = vec![0; 1 << 20];
    for name in &layout.selected {
        let target = base.tensor(name)?;
        file.seek(SeekFrom::Start(target.offset))?;
        for start in (0..target.length).step_by(buffer.len()) {
            let count = buffer.len().min(target.length - start);
            let range = updates.byte_range(name, start..start + count)?;
            updates.read_range(&range, &mut buffer[..count]).await?;
            file.write_all(&buffer[..count])?;
        }
    }
    updates.check_generation().await?;
    file.sync_all()?;
    Ok(layout.selected.len())
}

struct Pending(PathBuf);
impl Pending {
    async fn create(output: &Path) -> Result<(Self, ArchiveFile)> {
        let mut name = output.file_name().context("missing GGUF output filename")?.to_owned();
        name.push(format!(".{}.pending", std::process::id()));
        let path = output.with_file_name(name);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .await?;
        Ok((Self(path), file))
    }
}
impl Drop for Pending {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
