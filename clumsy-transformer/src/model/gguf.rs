//! Direct text-header renames shared by the supported GGUF importers. The importer
//! still owns computed geometry, tensor evidence and which token IDs are required.
use serde::Deserialize;

#[derive(Deserialize)]
pub(crate) struct Architecture<'a> {
    pub architecture: &'a str,
}

#[derive(Deserialize)]
pub(crate) struct TextGeometry {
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
    #[serde(rename = "attention.key_length")]
    pub key_length: u32,
    #[serde(rename = "attention.value_length")]
    pub value_length: u32,
    #[serde(rename = "rope.dimension_count")]
    pub rotary: u32,
    #[serde(rename = "rope.freq_base")]
    pub rope_theta: f32,
}
#[derive(Deserialize)]
pub(crate) struct Eos<T> {
    #[serde(rename = "tokenizer.ggml.eos_token_id")]
    pub eos_token_id: T,
}
