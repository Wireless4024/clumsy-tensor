//! SmolLM3 GGUF text geometry; tokenization is separate from token-ID inference.
use super::Config;
use crate::model::gguf::{
    Eos,
    HeadGeometry,
    TextGeometry,
};
use anyhow::{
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
    struct Smol {
        vocab_size: u32,
        #[serde(rename = "attention.rope_pattern")]
        rotary_layers: Option<Box<[bool]>>,
        #[serde(rename = "rope.scaling.type")]
        scaling: Option<Box<str>>,
    }
    let common: TextGeometry = a.deserialize_metadata("smollm3")?;
    let head: HeadGeometry<Option<u32>> = a.deserialize_metadata("smollm3")?;
    let g: Smol = a.deserialize_metadata("smollm3")?;
    let eos: Eos<u32> = a.deserialize_metadata("")?;
    let layers = common.layers(a)?;
    ensure!(
        a.weight_tensor("lm_head.weight")?.is_none(),
        "SmolLM3 requires a tied GGUF output"
    );
    ensure!(
        common.embedding_rows(a, "model.embed_tokens.weight")? == g.vocab_size as usize,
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
        "hidden_size": common.hidden_size,
        "intermediate_size": common.feed_forward_length,
        "hidden_act": "silu",
        "num_hidden_layers": layers,
        "num_attention_heads": common.num_attention_heads,
        "num_key_value_heads": common.num_key_value_heads,
        "head_dim": head.rotary,
        "vocab_size": g.vocab_size,
        "max_position_embeddings": common.max_position_embeddings,
        "rms_norm_eps": f64::from(common.rms_norm_eps),
        "rope_parameters": {"rope_theta": common.rope_theta},
        "tie_word_embeddings": true,
        "eos_token_id": eos.eos_token_id,
        "no_rope_layers": g.rotary_layers.map(|flags| flags.into_iter().map(u8::from).collect::<Vec<_>>()),
    }))?;
    ensure!(
        head.key_length.is_none_or(|d| d as usize == c.attention.head_dim())
            && head.value_length.is_none_or(|d| d as usize == c.attention.head_dim()),
        "unsupported SmolLM3 GGUF head widths"
    );
    Ok(c)
}
