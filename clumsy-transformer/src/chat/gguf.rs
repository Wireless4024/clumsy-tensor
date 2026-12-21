//! Embedded BPE tables are shared; the registered family owns tokenization policy.
use super::ChatAssets;
use anyhow::{
    Context,
    Result,
    anyhow,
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
};
use std::collections::{
    BTreeSet,
    HashSet,
};
use tokenizers::{
    AddedToken,
    SplitDelimiterBehavior,
    Tokenizer,
    models::bpe::{
        BPE,
        BpeBuilder,
        Vocab,
    },
    pre_tokenizers::{
        byte_level::ByteLevel,
        sequence::Sequence,
        split::{
            Split,
            SplitPattern,
        },
    },
};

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

pub(crate) struct Bpe<'a> {
    tokens: &'a [Box<str>],
    types: &'a [i32],
    merges: &'a [Box<str>],
    pub bos: Option<(&'a str, u32)>,
    pub unknown: Option<&'a str>,
    pub add_bos: bool,
}
impl<'a> Bpe<'a> {
    pub(crate) fn read(archive: &'a GgufArchive<'_>, model: &str, pre: Option<&str>) -> Result<Self> {
        let meta = archive.metadata();
        for (key, expected) in [("tokenizer.ggml.model", Some(model)), ("tokenizer.ggml.pre", pre)] {
            let found = match meta.get(key) {
                None => None,
                Some(MetadataValue::String(value)) => Some(value.as_ref()),
                _ => bail!("expected GGUF string {key}"),
            };
            ensure!(
                found == expected,
                "unsupported GGUF tokenizer: {key} is {}, expected {}",
                found.unwrap_or("<absent>"),
                expected.unwrap_or("<absent>")
            );
        }
        for key in [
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
            "unsupported GGUF tokenizer.ggml.precompiled_charsmap"
        );
        let tokens = strings(archive, "tokenizer.ggml.tokens")?;
        let Some(MetadataValue::Array(MetadataArray::I32(types))) = meta.get("tokenizer.ggml.token_type") else {
            bail!("expected GGUF tokenizer.ggml.token_type int32 array")
        };
        ensure!(
            !tokens.is_empty() && tokens.len() == types.len() && tokens.len() <= U24::MAX as usize,
            "invalid GGUF token/type counts"
        );
        let special = |name: &str| -> Result<Option<(&str, u32)>> {
            let key = format!("tokenizer.ggml.{name}_token_id");
            let Some(id) = token_id(archive, &key, tokens.len())? else {
                return Ok(None);
            };
            ensure!(
                matches!(types[id], 3 | 4),
                "invalid GGUF token type for {key} at ID {id}"
            );
            Ok(Some((&tokens[id], id as u32)))
        };
        for name in ["eos", "padding", "mask"] {
            special(name)?;
        }
        Ok(Self {
            tokens,
            types,
            merges: strings(archive, "tokenizer.ggml.merges")?,
            bos: special("bos")?,
            unknown: special("unknown")?.map(|(token, _)| token),
            add_bos: match meta.get("tokenizer.ggml.add_bos_token") {
                None => false,
                Some(MetadataValue::Bool(value)) => *value,
                _ => bail!("expected GGUF bool tokenizer.ggml.add_bos_token"),
            },
        })
    }

    pub(crate) fn build(
        &self,
        builder: BpeBuilder,
        mut added_token: impl FnMut(&str, i32) -> Result<Option<AddedToken>>,
    ) -> Result<Tokenizer> {
        let mut vocab = Vocab::with_capacity(self.tokens.len());
        let mut added = Vec::new();
        for (id, (token, &kind)) in self.tokens.iter().zip(self.types).enumerate() {
            // UNUSED slots neither match text nor render generated pieces. Never renumber later IDs.
            if kind == 5 {
                continue;
            }
            ensure!(
                !token.is_empty() && vocab.insert(token.to_string(), id as u32).is_none(),
                "empty or duplicate GGUF token at {id}"
            );
            if let Some(value) = added_token(token, kind).with_context(|| format!("invalid GGUF token at ID {id}"))? {
                added.push(value);
            }
        }
        let mut seen = HashSet::with_capacity(self.merges.len());
        let merges = self
            .merges
            .iter()
            .map(|merge| {
                ensure!(seen.insert(merge), "duplicate GGUF BPE merge: {merge}");
                let (a, b) = merge.split_once(' ').context("invalid GGUF BPE merge")?;
                ensure!(
                    !a.is_empty() && !b.is_empty() && !b.contains(' '),
                    "invalid GGUF BPE merge"
                );
                Ok((a.to_owned(), b.to_owned()))
            })
            .collect::<Result<Vec<_>>>()?;
        let model = builder
            .vocab_and_merges(vocab, merges)
            .build()
            .map_err(|e| anyhow!("invalid GGUF BPE tables: {e}"))?;
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.add_tokens(&added);
        Ok(tokenizer)
    }
}

pub(crate) fn byte_level(archive: &GgufArchive<'_>, pre: &str, split: &str, ignore_merges: bool) -> Result<Tokenizer> {
    let bpe = Bpe::read(archive, "gpt2", Some(pre))?;
    ensure!(!bpe.add_bos, "unsupported tokenizer.ggml.add_bos_token for {pre}");
    let mut tokenizer = bpe.build(BPE::builder().ignore_merges(ignore_merges), |token, kind| match kind {
        1 => Ok(None),
        3 | 4 => {
            ensure!(token.is_ascii(), "unsupported non-ASCII {pre} control/user token");
            Ok(Some(AddedToken::from(token, kind == 3).normalized(false)))
        }
        _ => bail!("unsupported {pre} token type {kind}"),
    })?;
    // Without an unknown token a missing byte would silently drop input.
    for byte in ByteLevel::alphabet() {
        ensure!(
            tokenizer.token_to_id(&byte.to_string()).is_some(),
            "incomplete GGUF byte alphabet: missing {byte:?}"
        );
    }
    let split = Split::new(
        SplitPattern::Regex(split.into()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(|e| anyhow!("invalid {pre} split: {e}"))?;
    let bytes = ByteLevel::new(false, false, false);
    tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![split.into(), bytes.into()])));
    tokenizer.with_decoder(Some(bytes));
    Ok(tokenizer)
}

impl ChatAssets {
    pub(crate) fn from_gguf(archive: &GgufArchive<'_>, tokenizer: Tokenizer) -> Result<Self> {
        let tokens = strings(archive, "tokenizer.ggml.tokens")?;
        let mut config = Map::new();
        for (key, name) in [
            ("eos", "eos_token"),
            ("padding", "pad_token"),
            ("bos", "bos_token"),
            ("unknown", "unk_token"),
            ("mask", "mask_token"),
        ] {
            if let Some(id) = token_id(archive, &format!("tokenizer.ggml.{key}_token_id"), tokens.len())? {
                config.insert(name.into(), Value::String(tokens[id].to_string()));
            } else {
                ensure!(key != "eos", "missing GGUF tokenizer EOS");
            }
        }
        Ok(Self {
            format_version: 1,
            chat_template: match archive.metadata().get("tokenizer.chat_template") {
                Some(MetadataValue::String(s)) if !s.trim().is_empty() => s.to_string(),
                _ => bail!("expected GGUF string tokenizer.chat_template"),
            },
            tokenizer_json: tokenizer
                .to_string(false)
                .map_err(|e| anyhow!("serialize GGUF tokenizer: {e}"))?,
            tokenizer_config_json: Some(serde_json::to_string(&config)?),
        })
    }
}

/// Token-ID callers need stop metadata, not a working tokenizer or template.
/// A tokenizer can list more entries than the model can generate.
pub(crate) fn generation_eos(archive: &GgufArchive<'_>, config: &crate::TransformerConfig) -> Result<Vec<U24>> {
    let vocab_size = config.vocab_size();
    let tokens = strings(archive, "tokenizer.ggml.tokens")?;
    let mut ids = BTreeSet::new();
    for name in ["eos", "eot", "eom", "fim_pad", "fim_rep", "fim_sep"] {
        if let Some(id) = token_id(archive, &format!("tokenizer.ggml.{name}_token_id"), tokens.len())? {
            ids.insert(id);
        } else {
            ensure!(name != "eos", "missing GGUF tokenizer EOS");
        }
    }
    let extra = config.gguf()?.extra_stops;
    if !extra.is_empty() {
        for (id, token) in tokens.iter().enumerate() {
            if extra.contains(&token.as_ref()) {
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
