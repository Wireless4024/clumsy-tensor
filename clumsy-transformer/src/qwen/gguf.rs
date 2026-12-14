//! Fields shared by Qwen text components that take their config from a sidecar,
//! not from the GGUF. Head widths and rotary sections are component-specific.
use crate::model::gguf::Architecture;
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::GgufArchive;
use serde::Deserialize;

#[derive(Debug, Deserialize, PartialEq)]
pub(super) struct TextHeader {
    pub block_count: u32,
    pub context_length: u32,
    pub embedding_length: u32,
    pub feed_forward_length: u32,
    #[serde(rename = "attention.head_count")]
    pub heads: u32,
    #[serde(rename = "attention.head_count_kv")]
    pub kv_heads: u32,
    #[serde(rename = "attention.layer_norm_rms_epsilon")]
    pub rms_epsilon: f32,
    #[serde(rename = "rope.freq_base")]
    pub rope_base: f32,
}
impl TextHeader {
    pub(super) fn check(
        &self,
        archive: &GgufArchive<'_>,
        architecture: &str,
        embedding: &str,
        vocab: usize,
    ) -> Result<()> {
        let general: Architecture = archive.deserialize_metadata("general")?;
        ensure!(
            general.architecture == architecture,
            "expected GGUF architecture {architecture}, found {}",
            general.architecture
        );
        let actual: Self = archive.deserialize_metadata(architecture)?;
        ensure!(
            &actual == self,
            "{architecture} GGUF disagrees with config: expected {self:?}, found {actual:?}"
        );
        ensure!(
            archive
                .weight_tensor(embedding)?
                .with_context(|| format!("missing {embedding}"))?
                .shape
                .as_ref()
                == [vocab, self.embedding_length as usize],
            "{architecture} GGUF token table shape disagrees with config"
        );
        Ok(())
    }
}
