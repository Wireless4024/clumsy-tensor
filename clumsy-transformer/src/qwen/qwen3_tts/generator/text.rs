//! Local Qwen2 tokenization and the Qwen3-TTS assistant wrapper.
// Adapted from Transformers 4.57.3 convert_slow_tokenizer.py::Qwen2Converter.
// Copyright 2018 The HuggingFace Inc. team.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: construct the equivalent Rust Tokenizers description from local
// vocabulary/merges and added-token metadata, without Python or Hub heuristics.
use super::Config;
use anyhow::{
    Context,
    anyhow,
    ensure,
};
use clumsy_nn::{
    Result,
    U24,
};
use serde::Deserialize;
use serde_json::json;
use std::path::Path;
use tokenizers::Tokenizer;

fn add_prefix_space(metadata: &serde_json::Value) -> Result<bool> {
    Ok(Option::<bool>::deserialize(&metadata["add_prefix_space"])
        .context("invalid Qwen2 add_prefix_space")?
        .unwrap_or(false))
}

pub struct TextProcessor {
    tokenizer: Tokenizer,
    vocabulary: usize,
    positions: usize,
}
impl TextProcessor {
    /// Use a supplied tokenizer.json unchanged, or reconstruct the declared
    /// Qwen2 tokenizer from vocab.json, merges.txt and tokenizer_config.json.
    /// The fallback follows the normal Qwen Hub-ID path, including NFC, without
    /// Transformers 4.57.3's unrelated local-path Mistral regex substitution.
    pub fn load(directory: impl AsRef<Path>, config: &Config) -> Result<Self> {
        let directory = directory.as_ref();
        let metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(directory.join("tokenizer_config.json"))?)?;
        ensure!(
            matches!(
                metadata["tokenizer_class"].as_str(),
                Some("Qwen2Tokenizer" | "Qwen2TokenizerFast")
            ),
            "Qwen3-TTS requires Qwen2 tokenizer metadata"
        );
        let bytes = match std::fs::read(directory.join("tokenizer.json")) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                let vocab: serde_json::Value = serde_json::from_slice(&std::fs::read(directory.join("vocab.json"))?)?;
                let merges = std::fs::read_to_string(directory.join("merges.txt"))?;
                let mut pairs = Vec::new();
                for line in merges
                    .lines()
                    .filter(|line| !line.is_empty() && !line.starts_with("#version:"))
                {
                    let parts = line.split_whitespace().collect::<Vec<_>>();
                    ensure!(parts.len() == 2, "invalid Qwen2 merge pair");
                    pairs.push([parts[0].to_owned(), parts[1].to_owned()]);
                }
                let mut added = Vec::new();
                for (id, value) in metadata["added_tokens_decoder"]
                    .as_object()
                    .context("missing Qwen2 added-token metadata")?
                {
                    let mut value = value.clone();
                    value
                        .as_object_mut()
                        .context("invalid Qwen2 added token")?
                        .insert("id".into(), id.parse::<u32>()?.into());
                    added.push(value);
                }
                added.sort_by_key(|value| value["id"].as_u64());
                let pattern = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
                serde_json::to_vec(&json!({
                    "version":"1.0", "truncation":null, "padding":null, "added_tokens":added,
                    "normalizer":{"type":"NFC"},
                    "pre_tokenizer":{"type":"Sequence", "pretokenizers":[
                        {"type":"Split", "pattern":{"Regex":pattern}, "behavior":"Isolated", "invert":false},
                        {"type":"ByteLevel", "add_prefix_space":add_prefix_space(&metadata)?, "trim_offsets":true, "use_regex":false}]},
                    "post_processor":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true},
                    "decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},
                    "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"",
                        "end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,
                        "vocab":vocab,"merges":pairs}
                }))?
            }
            Err(error) => return Err(error).context("reading Qwen3-TTS tokenizer.json"),
        };
        let mut tokenizer = Tokenizer::from_bytes(bytes).map_err(|error| anyhow!("Qwen2 tokenizer: {error}"))?;
        tokenizer
            .with_truncation(None)
            .map_err(|error| anyhow!("Qwen2 truncation: {error}"))?;
        tokenizer.with_padding(None);
        let vocabulary = config.talker_config.text_vocab_size;
        ensure!(
            tokenizer.get_vocab(true).values().all(|&id| (id as usize) < vocabulary),
            "tokenizer exceeds Qwen3-TTS text vocabulary"
        );
        for (text, id) in [
            ("<|im_start|>", config.im_start_token_id),
            ("<|im_end|>", config.im_end_token_id),
            ("<tts_pad>", config.tts_pad_token_id),
            ("<tts_text_bos>", config.tts_bos_token_id),
            ("<tts_text_eod>", config.tts_eos_token_id),
        ] {
            ensure!(
                tokenizer.token_to_id(text) == Some(id),
                "Qwen3-TTS tokenizer control {text} disagrees with config"
            );
        }
        let role = tokenizer
            .encode("assistant\n", false)
            .map_err(|error| anyhow!("Qwen2 role: {error}"))?;
        ensure!(
            role.get_ids() == [config.assistant_token_id, 198],
            "unsupported Qwen3-TTS assistant role encoding"
        );
        Ok(Self {
            tokenizer,
            vocabulary,
            positions: config.talker_config.stack.backbone.max_position_embeddings,
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<U24>> {
        ensure!(!text.trim().is_empty(), "TTS text must not be empty");
        let wrapped = format!("<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n");
        let encoded = self
            .tokenizer
            .encode(wrapped, false)
            .map_err(|error| anyhow!("Qwen2 encoding: {error}"))?;
        ensure!(
            encoded.len() > 8 && encoded.len() <= self.positions,
            "TTS text exceeds token capacity"
        );
        ensure!(
            encoded
                .get_ids()
                .iter()
                .all(|&id| (id as usize) < self.vocabulary && id <= U24::MAX),
            "TTS text token outside vocabulary"
        );
        Ok(encoded.get_ids().iter().map(|&id| U24::new(id)).collect())
    }
    /// The model's user-role description prefix, separate from spoken text.
    pub fn encode_instruction(&self, text: &str) -> Result<Vec<U24>> {
        ensure!(!text.trim().is_empty(), "voice description must not be empty");
        let encoded = self
            .tokenizer
            .encode(format!("<|im_start|>user\n{text}<|im_end|>\n"), false)
            .map_err(|error| anyhow!("Qwen2 instruction encoding: {error}"))?;
        ensure!(
            encoded.len() > 5 && encoded.len() <= self.positions,
            "voice description exceeds token capacity"
        );
        ensure!(
            encoded
                .get_ids()
                .iter()
                .all(|&id| (id as usize) < self.vocabulary && id <= U24::MAX),
            "voice description token outside vocabulary"
        );
        Ok(encoded.get_ids().iter().map(|&id| U24::new(id)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_space_is_an_optional_boolean() -> Result<()> {
        assert!(!add_prefix_space(&json!({}))?);
        assert!(!add_prefix_space(&json!({"add_prefix_space": null}))?);
        for value in [false, true] {
            assert_eq!(add_prefix_space(&json!({"add_prefix_space": value}))?, value);
        }
        assert!(add_prefix_space(&json!({"add_prefix_space": "false"})).is_err());
        Ok(())
    }
}
