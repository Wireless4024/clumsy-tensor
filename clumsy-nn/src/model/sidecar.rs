use anyhow::{
    Context,
    Result,
    ensure,
};
use serde::de::DeserializeOwned;
use std::{
    fs::File,
    io::Read,
    path::Path,
};

/// Per-file limits for checkpoint sidecars, not weights, shard indexes or
/// metadata embedded in an archive. Select by purpose, not by local filename:
/// an explicit override or cached blob need not have its original name.
#[derive(Clone, Copy, Debug)]
pub enum Sidecar {
    /// Model, processor, generation, scheduler or adapter configuration (1 MiB).
    Config,
    /// `tokenizer_config.json` (4 MiB).
    TokenizerConfig,
    /// `tokenizer.json`, `vocab.json` or `merges.txt` (32 MiB each).
    Tokenizer,
    /// Whisper's smaller `tokenizer.json` budget (16 MiB).
    WhisperTokenizer,
}

impl Sidecar {
    /// Read one byte past the limit so even a valid prefix cannot pass as the
    /// whole file. Do not rely on a length observed before the read.
    pub fn bytes(self, path: impl AsRef<Path>) -> Result<Vec<u8>> {
        let path = path.as_ref();
        let limit = match self {
            Self::Config => 1,
            Self::TokenizerConfig => 4,
            Self::Tokenizer => 32,
            Self::WhisperTokenizer => 16,
        } * 1024
            * 1024;
        let mut bytes = Vec::new();
        File::open(path)
            .with_context(|| format!("open {}", path.display()))?
            .take(limit + 1)
            .read_to_end(&mut bytes)
            .with_context(|| format!("read {}", path.display()))?;
        ensure!(bytes.len() as u64 <= limit, "{} exceeds {limit} bytes", path.display());
        Ok(bytes)
    }

    /// Only a missing file permits a fallback to other assets.
    pub fn optional_bytes(self, path: impl AsRef<Path>) -> Result<Option<Vec<u8>>> {
        match self.bytes(path) {
            Err(e)
                if e.downcast_ref::<std::io::Error>()
                    .is_some_and(|e| e.kind() == std::io::ErrorKind::NotFound) =>
            {
                Ok(None)
            }
            result => result.map(Some),
        }
    }

    /// Preserve the original UTF-8 text, including whitespace.
    pub fn text(self, path: impl AsRef<Path>) -> Result<String> {
        let path = path.as_ref();
        String::from_utf8(self.bytes(path)?).with_context(|| format!("decode {} as UTF-8", path.display()))
    }

    pub fn json<T: DeserializeOwned>(self, path: impl AsRef<Path>) -> Result<T> {
        let path = path.as_ref();
        serde_json::from_slice(&self.bytes(path)?).with_context(|| format!("parse {}", path.display()))
    }
}
