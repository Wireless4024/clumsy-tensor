//! GGUF text geometry. Importers choose which widths must be present and
//! supply family-specific tensor evidence, rotary policy and token IDs.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::GgufArchive;
use serde::Deserialize;

pub(super) fn architecture<'a>(archive: &'a GgufArchive<'_>) -> Result<&'a str> {
    #[derive(Deserialize)]
    struct General<'a> {
        architecture: &'a str,
    }
    Ok(archive.deserialize_metadata::<General>("general")?.architecture)
}

pub(super) fn check_architecture(archive: &GgufArchive<'_>, expected: &str) -> Result<()> {
    let found = architecture(archive)?;
    ensure!(
        found == expected,
        "expected GGUF architecture {expected}, found {found}"
    );
    Ok(())
}

#[derive(Debug, Deserialize, PartialEq)]
pub(crate) struct TextGeometry<Ffn = u32> {
    pub feed_forward_length: Ffn,
    #[serde(rename = "block_count")]
    pub num_hidden_layers: u32,
    #[serde(rename = "embedding_length")]
    pub hidden_size: u32,
    #[serde(rename = "attention.head_count")]
    pub num_attention_heads: u32,
    #[serde(rename = "attention.head_count_kv")]
    pub num_key_value_heads: u32,
    #[serde(rename = "context_length")]
    pub max_position_embeddings: u32,
    #[serde(rename = "attention.layer_norm_rms_epsilon")]
    pub rms_norm_eps: f32,
    #[serde(rename = "rope.freq_base")]
    pub rope_theta: f32,
}
impl<Ffn> TextGeometry<Ffn> {
    /// Bound per-layer allocations before expanding metadata or schedules.
    pub fn layers(&self, archive: &GgufArchive<'_>) -> Result<usize> {
        let layers = self.num_hidden_layers as usize;
        ensure!(layers <= archive.tensors().len(), "invalid GGUF block_count");
        Ok(layers)
    }
    pub fn embedding_rows(&self, archive: &GgufArchive<'_>, name: &str) -> Result<usize> {
        let table = archive
            .weight_tensor(name)?
            .with_context(|| format!("missing GGUF token embedding {name}"))?;
        ensure!(
            table.shape.len() == 2 && table.shape[1] == self.hidden_size as usize,
            "invalid GGUF embedding shape for {name}"
        );
        Ok(table.shape[0])
    }
}
impl TextGeometry {
    /// Check the header against a separately supplied HF configuration.
    pub fn check(&self, archive: &GgufArchive<'_>, family: &str, embedding: &str, vocab: usize) -> Result<()> {
        check_architecture(archive, family)?;
        let actual: Self = archive.deserialize_metadata(family)?;
        ensure!(
            &actual == self,
            "{family} GGUF disagrees with config: expected {self:?}, found {actual:?}"
        );
        ensure!(
            self.embedding_rows(archive, embedding)? == vocab,
            "{family} GGUF token table shape disagrees with config"
        );
        Ok(())
    }
}

/// Keeping required widths as `u32` makes a missing GGUF key a parse error.
#[derive(Deserialize)]
pub(crate) struct HeadGeometry<Width = u32, Rotary = u32> {
    #[serde(rename = "attention.key_length")]
    pub key_length: Width,
    #[serde(rename = "attention.value_length")]
    pub value_length: Width,
    #[serde(rename = "rope.dimension_count")]
    pub rotary: Rotary,
}
#[derive(Deserialize)]
pub(crate) struct Eos<T> {
    #[serde(rename = "tokenizer.ggml.eos_token_id")]
    pub eos_token_id: T,
}
