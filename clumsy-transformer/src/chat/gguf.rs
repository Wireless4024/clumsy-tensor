//! Qwen35 GGUF byte-level BPE assets. GGUF token indices are vocabulary IDs;
//! unlike the HF sidecar, this pre-tokenizer does not normalize Unicode to NFC.
use super::ChatAssets;
use anyhow::{
    Context,
    Result,
    bail,
    ensure,
};
use clumsy_nn::{
    GgufArchive,
    MetadataArray,
    MetadataValue,
    U24,
};
use serde_json::{
    Map,
    Value,
    json,
};
use std::collections::{
    BTreeMap,
    BTreeSet,
};

// Qwen3.5 tokenizer.json split expression for the qwen35 pre-tokenizer.
const SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

fn strings<'a>(archive: &'a GgufArchive<'_>, key: &str) -> Result<&'a [Box<str>]> {
    match archive.metadata().get(key) {
        Some(MetadataValue::Array(MetadataArray::String(s))) => Ok(s),
        _ => bail!("expected GGUF string array {key}"),
    }
}
fn token_id(archive: &GgufArchive<'_>, key: &str, len: usize) -> Result<Option<usize>> {
    match archive.metadata().get(key) {
        None => Ok(None),
        Some(MetadataValue::U32(id)) if (*id as usize) < len => Ok(Some(*id as usize)),
        _ => bail!("invalid GGUF token ID {key}"),
    }
}
fn is_qwen35_bpe(archive: &GgufArchive<'_>) -> bool {
    let is =
        |key, expected| matches!(archive.metadata().get(key), Some(MetadataValue::String(s)) if s.as_ref() == expected);
    is("tokenizer.ggml.model", "gpt2") && is("tokenizer.ggml.pre", "qwen35")
}

impl ChatAssets {
    pub(crate) fn gguf_tokenizer_json(archive: &GgufArchive<'_>) -> Result<String> {
        let meta = archive.metadata();
        ensure!(
            is_qwen35_bpe(archive),
            "unsupported GGUF chat tokenizer (supported: gpt2/qwen35)"
        );
        for key in [
            "tokenizer.ggml.add_bos_token",
            "tokenizer.ggml.add_eos_token",
            "tokenizer.ggml.add_sep_token",
            "tokenizer.ggml.add_space_prefix",
            "tokenizer.ggml.remove_extra_whitespaces",
        ] {
            ensure!(
                matches!(meta.get(key), None | Some(MetadataValue::Bool(false))),
                "unsupported {key}"
            );
        }
        ensure!(
            !meta.contains_key("tokenizer.ggml.precompiled_charsmap"),
            "unsupported qwen35 normalization map"
        );
        let tokens = strings(archive, "tokenizer.ggml.tokens")?;
        let Some(MetadataValue::Array(MetadataArray::I32(types))) = meta.get("tokenizer.ggml.token_type") else {
            bail!("expected GGUF tokenizer.ggml.token_type int32 array")
        };
        ensure!(
            !tokens.is_empty() && tokens.len() == types.len() && tokens.len() <= U24::MAX as usize,
            "invalid GGUF token/type counts"
        );
        let mut vocab = BTreeMap::new();
        let mut added = Vec::new();
        for (id, (token, &kind)) in tokens.iter().zip(types.iter()).enumerate() {
            match kind {
                1 => (),
                3 | 4 => {
                    ensure!(
                        token.is_ascii(),
                        "unsupported non-ASCII qwen35 control/user token: {id}"
                    );
                    added.push(json!({"id":id,"content":token,"single_word":false,"lstrip":false,
                        "rstrip":false,"normalized":false,"special":kind == 3}));
                }
                // UNUSED slots must neither match text nor render generated pieces.
                5 => continue,
                _ => bail!("unsupported qwen35 token type {kind} at ID {id}"),
            }
            ensure!(
                !token.is_empty() && vocab.insert(token.as_ref(), id).is_none(),
                "empty or duplicate GGUF token at {id}"
            );
        }
        let merges = strings(archive, "tokenizer.ggml.merges")?
            .iter()
            .map(|merge| {
                let (a, b) = merge.split_once(' ').context("invalid GGUF BPE merge")?;
                ensure!(
                    !a.is_empty() && !b.is_empty() && !b.contains(' '),
                    "invalid GGUF BPE merge"
                );
                Ok([a, b])
            })
            .collect::<Result<Vec<_>>>()?;
        let byte_level = json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false});
        Ok(serde_json::to_string(&json!({
            "version":"1.0","added_tokens":added,"normalizer":null,"pre_tokenizer":{"type":"Sequence","pretokenizers":[
                {"type":"Split","pattern":{"Regex":SPLIT},"behavior":"Isolated","invert":false},byte_level]},
            "decoder":byte_level,"model":{"type":"BPE","vocab":vocab,"merges":merges}
        }))?)
    }

    pub(crate) fn from_gguf(archive: &GgufArchive<'_>) -> Result<Self> {
        let tokenizer_json = Self::gguf_tokenizer_json(archive)?;
        let tokens = strings(archive, "tokenizer.ggml.tokens")?;
        let Some(MetadataValue::Array(MetadataArray::I32(types))) = archive.metadata().get("tokenizer.ggml.token_type")
        else {
            bail!("expected GGUF tokenizer.ggml.token_type int32 array")
        };
        let mut config = Map::new();
        for (key, name) in [("eos", "eos_token"), ("padding", "pad_token"), ("bos", "bos_token")] {
            if let Some(id) = token_id(archive, &format!("tokenizer.ggml.{key}_token_id"), tokens.len())? {
                ensure!(matches!(types[id], 3 | 4), "invalid GGUF {key} token type");
                config.insert(name.into(), Value::String(tokens[id].to_string()));
            } else {
                ensure!(key != "eos", "missing GGUF tokenizer EOS");
            }
        }
        Ok(Self {
            format_version: 1,
            tokenizer_json,
            chat_template: match archive.metadata().get("tokenizer.chat_template") {
                Some(MetadataValue::String(s)) if !s.is_empty() => s.to_string(),
                _ => bail!("expected GGUF string tokenizer.chat_template"),
            },
            tokenizer_config_json: Some(serde_json::to_string(&config)?),
        })
    }
}

/// Qwen35 supplements the file's stop IDs with conventional control tokens,
/// including for token-ID callers that do not load an embedded tokenizer.
/// A tokenizer can list more entries than the model can generate.
pub(crate) fn generation_eos(archive: &GgufArchive<'_>, vocab_size: usize) -> Result<Vec<U24>> {
    let tokens = strings(archive, "tokenizer.ggml.tokens")?;
    let mut ids = BTreeSet::new();
    for name in ["eos", "eot", "eom", "fim_pad", "fim_rep", "fim_sep"] {
        if let Some(id) = token_id(archive, &format!("tokenizer.ggml.{name}_token_id"), tokens.len())? {
            ids.insert(id);
        } else {
            ensure!(name != "eos", "missing GGUF tokenizer EOS");
        }
    }
    if matches!(archive.metadata().get("general.architecture"), Some(MetadataValue::String(name)) if name.as_ref() == "qwen35")
    {
        for (id, token) in tokens.iter().enumerate() {
            if matches!(
                token.as_ref(),
                "<|endoftext|>" | "<|im_end|>" | "<|fim_pad|>" | "<|repo_name|>" | "<|file_sep|>"
            ) {
                ids.insert(id);
            }
        }
    }
    ids.into_iter()
        .map(|id| {
            ensure!(id < vocab_size, "GGUF stop ID {id} is outside the model vocabulary");
            U24::checked(u32::try_from(id)?).context("GGUF stop ID exceeds U24")
        })
        .collect()
}
