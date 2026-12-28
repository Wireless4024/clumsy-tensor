//! Native GGUF-layout inference checkpoints. Replacements own complete packed rows,
//! not optimizer state or differences to be added to the base.
use super::*;
use sha2::{
    Digest,
    Sha256,
};

pub(crate) const KEY: &str = "clumsy.gguf_qat.v1";
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Layout {
    pub selected: BTreeSet<Rc<str>>,
    pub packed_decode: bool,
    /// Only a replacement file needs the original archive.
    pub base_sha256: Option<[u8; 32]>,
}

impl<'a> SourceArchive<'a> {
    pub(crate) fn qat_layout(&self) -> Result<Option<Layout>> {
        if !self.has_schema(crate::STATE_METADATA_KEY) {
            return Ok(None);
        }
        self.saved_state()?
            .metadata
            .get(KEY)
            .map(|record| serde_json::from_str(record).context("invalid GGUF QAT layout"))
            .transpose()
    }
    /// Whether this archive uses the original GGUF tensor conventions, even if
    /// its container is a standalone native checkpoint.
    pub fn uses_gguf_layout(&self) -> Result<bool> {
        Ok(self.is_gguf() || self.qat_layout()?.is_some())
    }
    pub(crate) async fn gguf_digest(&self) -> Result<[u8; 32]> {
        ensure!(self.is_original_gguf(), "QAT base must be an original GGUF");
        self.check_generation().await?;
        let mut digest = Sha256::new();
        let mut buffer = vec![0; 1 << 20];
        // Verification reads the original container, not model tensors. Leave
        // placement's payload reader unstarted so it can select its upload policy.
        for (source, shard) in self.sources.iter().zip(&self.shards) {
            let length = shard.length;
            digest.update(length.to_le_bytes());
            match source {
                Source::Bytes { bytes, .. } => digest.update(bytes.as_ref()),
                Source::File { file, failed, .. } => {
                    ensure!(!failed.get(), "cannot verify a failed source reader");
                    let mut offset = 0;
                    while offset < length {
                        let count = (length - offset).min(buffer.len() as u64) as usize;
                        io::read_exact(file, offset, &mut buffer, count, self.io_options).await?;
                        digest.update(&buffer[..count]);
                        offset += count as u64;
                    }
                }
            }
        }
        self.check_generation().await?;
        Ok(digest.finalize().into())
    }
    /// Apply a trainable-only native export to its exact GGUF base. Only selected
    /// tensor descriptors switch backing files. Frozen data stays on the base.
    pub async fn with_gguf_replacements(mut self, other: SourceArchive<'a>) -> Result<Self> {
        let (layout, original) = self.validate_replacements(&other).await?;
        let mut metadata = original.metadata.clone();
        metadata.insert(KEY.into(), serde_json::to_string(&layout)?.into());
        let schema = crate::checkpoint::immutable_schema(&original.state, &original.aliases, &metadata)?;
        self.replace_schema(crate::STATE_METADATA_KEY, schema);
        let first = self.sources.len();
        for (source, mut shard) in other.sources.into_iter().zip(other.shards) {
            shard.metadata.clear();
            self.append_shard(source, shard)?;
        }
        for (name, mut tensor) in other.tensors {
            tensor.shard += first;
            self.tensors.insert(name, tensor);
        }
        Ok(self)
    }
    pub(super) async fn validate_replacements(&self, other: &Self) -> Result<(Layout, Rc<SavedState>)> {
        ensure!(self.is_original_gguf(), "replacements need an original GGUF");
        let mut layout = other.qat_layout()?.context("missing GGUF replacements record")?;
        let digest = layout
            .base_sha256
            .take()
            .context("expected trainable-only export, not full weights")?;
        let original = self.saved_state()?;
        let replacements = other.saved_state()?;
        ensure!(
            !layout.selected.is_empty()
                && other.tensors.keys().eq(layout.selected.iter())
                && replacements.aliases.is_empty(),
            "replacement inventory differs from selection"
        );
        for name in &layout.selected {
            let a = original.state_info(name)?;
            let b = replacements.state_info(name)?;
            ensure!(
                a.encoding.is_some()
                    && a.encoding == b.encoding
                    && a.shape == b.shape
                    && a.dtype == b.dtype
                    && a.role == b.role
                    && self.tensor(name)?.length == other.tensor(name)?.length,
                "replacement descriptor mismatch for {name}"
            );
        }
        ensure!(
            self.gguf_digest().await? == digest,
            "GGUF replacements belong to a different base"
        );
        Ok((layout, original))
    }
}
