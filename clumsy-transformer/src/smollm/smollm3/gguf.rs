//! SmolLM3 GGUF text geometry; tokenization is separate from token-ID inference.
use super::Config;
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::GgufArchive;

pub(super) fn tokenizer(archive: &GgufArchive<'_>, _vocab_size: usize) -> Result<tokenizers::Tokenizer> {
    // SmolLM3 tokenizer.json groups up to three digits and prefers exact vocabulary hits.
    const SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    crate::chat::gguf::byte_level(archive, "smaug-bpe", SPLIT, true)
}

pub(super) fn config(a: &GgufArchive<'_>) -> Result<Config> {
    #[derive(serde::Deserialize)]
    struct Geometry {
        block_count: u32,
        embedding_length: u32,
        feed_forward_length: u32,
        context_length: u32,
        vocab_size: u32,
        #[serde(rename = "attention.head_count")]
        heads: u32,
        #[serde(rename = "attention.head_count_kv")]
        kv_heads: u32,
        #[serde(rename = "attention.layer_norm_rms_epsilon")]
        epsilon: f32,
        #[serde(rename = "attention.key_length")]
        key_length: Option<u32>,
        #[serde(rename = "attention.value_length")]
        value_length: Option<u32>,
        #[serde(rename = "attention.rope_pattern")]
        rotary_layers: Option<Vec<bool>>,
        #[serde(rename = "rope.dimension_count")]
        rotary: u32,
        #[serde(rename = "rope.freq_base")]
        theta: f32,
        #[serde(rename = "rope.scaling.type")]
        scaling: Option<Box<str>>,
    }
    let g: Geometry = a.deserialize_metadata("smollm3")?;
    let eos: crate::model::gguf::Eos<u32> = a.deserialize_metadata("")?;
    ensure!(
        g.block_count as usize <= a.tensors().len(),
        "invalid SmolLM3 GGUF block count"
    );
    ensure!(
        a.weight_tensor("lm_head.weight")?.is_none(),
        "SmolLM3 requires a tied GGUF output"
    );
    ensure!(
        a.weight_tensor("model.embed_tokens.weight")?
            .context("missing GGUF token embedding")?
            .shape
            .as_ref()
            == [g.vocab_size as usize, g.embedding_length as usize],
        "SmolLM3 GGUF embedding disagrees with geometry"
    );
    ensure!(
        g.scaling.as_deref().is_none_or(|kind| kind == "none")
            && !a
                .metadata()
                .keys()
                .any(|k| (g.scaling.is_none() && k.starts_with("smollm3.rope.scaling."))
                    || k.starts_with("smollm3.attention.sliding_window"))
            && !a.tensors().contains_key("rope_freqs.weight"),
        "SmolLM3 requires unscaled full-context GGUF attention"
    );
    ensure!(
        !a.tensors().keys().any(|k| k.ends_with(".bias")),
        "biased SmolLM3 projections are not supported"
    );
    let c: Config = serde_json::from_value(serde_json::json!({
        "model_type": "smollm3",
        "hidden_size": g.embedding_length,
        "intermediate_size": g.feed_forward_length,
        "hidden_act": "silu",
        "num_hidden_layers": g.block_count,
        "num_attention_heads": g.heads,
        "num_key_value_heads": g.kv_heads,
        "head_dim": g.rotary,
        "vocab_size": g.vocab_size,
        "max_position_embeddings": g.context_length,
        "rms_norm_eps": f64::from(g.epsilon),
        "rope_parameters": {"rope_theta": g.theta},
        "tie_word_embeddings": true,
        "eos_token_id": eos.eos_token_id,
        "no_rope_layers": g.rotary_layers.map(|flags| flags.into_iter().map(u8::from).collect::<Vec<_>>()),
    }))?;
    ensure!(
        g.key_length.is_none_or(|d| d as usize == c.attention.head_dim())
            && g.value_length.is_none_or(|d| d as usize == c.attention.head_dim()),
        "unsupported SmolLM3 GGUF head widths"
    );
    Ok(c)
}
