//! Checkpoint-owned ASR prompting, canonical languages and output markers.
// Adapted from Transformers 5.20.1 processing_qwen3_asr.py and audio_utils.py.
// Copyright 2026 The HuggingFace Inc. team. All rights reserved.
// Copyright 2023 The HuggingFace Inc. team and the librosa & torchaudio authors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: bounded batch-one rendering through the shared Rust chat template,
// checked placeholder expansion and explicit partial-header handling.
use super::Config;
use crate::chat::{
    ChatAssets,
    ChatTokenizer,
};
use crate::pretrained::read_bounded_json;
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Result,
    U24,
};
use serde::Serialize;
use serde_json::json;
use std::{
    io::Read,
    path::Path,
};

pub const LANGUAGES: &[(&str, &str)] = &[
    ("ar", "Arabic"),
    ("yue", "Cantonese"),
    ("zh", "Chinese"),
    ("cs", "Czech"),
    ("da", "Danish"),
    ("nl", "Dutch"),
    ("en", "English"),
    ("fil", "Filipino"),
    ("fi", "Finnish"),
    ("fr", "French"),
    ("de", "German"),
    ("el", "Greek"),
    ("hi", "Hindi"),
    ("hu", "Hungarian"),
    ("id", "Indonesian"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("mk", "Macedonian"),
    ("ms", "Malay"),
    ("fa", "Persian"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("ro", "Romanian"),
    ("ru", "Russian"),
    ("es", "Spanish"),
    ("sv", "Swedish"),
    ("th", "Thai"),
    ("tr", "Turkish"),
    ("vi", "Vietnamese"),
];

/// Accept a case-insensitive ISO code or full name, as the HF processor does.
pub fn language(value: &str) -> Result<&'static str> {
    LANGUAGES
        .iter()
        .find(|(code, name)| value.eq_ignore_ascii_case(code) || value.eq_ignore_ascii_case(name))
        .map(|(_, name)| *name)
        .with_context(|| format!("unsupported ASR language {value:?}"))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ParsedOutput {
    pub text: String,
    pub language: Option<String>,
}

/// Split only the first delimiter. Literal delimiter text within the transcript
/// is retained. No repetition cleanup or other transcript rewriting is applied.
pub fn parse_output(raw: &str) -> ParsedOutput {
    let raw = raw.trim();
    let raw = raw.strip_prefix("assistant\n").unwrap_or(raw).trim();
    let Some((prefix, text)) = raw.split_once("<asr_text>") else {
        // An unfinished format header is not transcript text, including when
        // the model emits EOS before the delimiter instead of reaching a cap.
        let header = raw.get(..8).is_some_and(|v| v.eq_ignore_ascii_case("language"))
            && (raw.len() == 8 || raw[8..].starts_with(char::is_whitespace));
        return ParsedOutput {
            text: if header { String::new() } else { raw.to_owned() },
            language: None,
        };
    };
    let prefix = prefix.lines().find(|line| !line.trim().is_empty()).unwrap_or("").trim();
    let name = if prefix
        .get(..9)
        .is_some_and(|start| start.eq_ignore_ascii_case("language "))
    {
        prefix[9..].trim()
    } else {
        prefix
    };
    ParsedOutput {
        text: text.trim().to_owned(),
        language: (!name.is_empty() && !name.eq_ignore_ascii_case("none")).then(|| name.to_owned()),
    }
}

pub struct TextProcessor {
    tokenizer: ChatTokenizer,
    vocabulary: usize,
    positions: usize,
    audio_token: u32,
    decoded_token_bytes: usize,
}
impl TextProcessor {
    pub fn load(directory: impl AsRef<Path>, config: &Config) -> Result<Self> {
        ensure!(
            (1..=8).contains(&config.eos_token_id.len())
                && !config.eos_token_id.contains(&config.audio_token_id)
                && (config.pad_token_id as usize) < config.text_config.vocab_size,
            "invalid ASR control tokens"
        );
        let directory = directory.as_ref();
        let tokenizer = read_bounded_json(&directory.join("tokenizer.json"), 32 * 1024 * 1024)?;
        ensure!(
            tokenizer.pointer("/model/type").and_then(serde_json::Value::as_str) == Some("BPE")
                && tokenizer.pointer("/decoder/type").and_then(serde_json::Value::as_str) == Some("ByteLevel"),
            "ASR requires its BPE tokenizer with a ByteLevel decoder"
        );
        let metadata = read_bounded_json(&directory.join("tokenizer_config.json"), 4 * 1024 * 1024)?;
        let mut template = String::new();
        std::fs::File::open(directory.join("chat_template.jinja"))?
            .take(1024 * 1024 + 1)
            .read_to_string(&mut template)?;
        ensure!(template.len() <= 1024 * 1024, "ASR template exceeds metadata limit");
        let assets: ChatAssets = serde_json::from_value(json!({
            "format_version":1, "tokenizer_json":serde_json::to_string(&tokenizer)?,
            "tokenizer_config_json":serde_json::to_string(&metadata)?, "chat_template":template,
        }))?;
        let tokenizer = ChatTokenizer::from_assets(&assets)?;
        let raw = tokenizer.raw_tokenizer();
        ensure!(
            raw.get_vocab(true)
                .values()
                .all(|&id| (id as usize) < config.text_config.vocab_size),
            "ASR tokenizer exceeds model vocabulary"
        );
        ensure!(
            raw.token_to_id("<|audio_pad|>") == Some(config.audio_token_id),
            "ASR audio placeholder disagrees with model config"
        );
        for marker in [
            "<|im_start|>",
            "<|im_end|>",
            "<|audio_start|>",
            "<|audio_end|>",
            "<asr_text>",
        ] {
            let id = raw
                .token_to_id(marker)
                .with_context(|| format!("ASR tokenizer lacks {marker}"))?;
            ensure!(
                raw.encode(marker, false).map_err(|e| anyhow::anyhow!(e))?.get_ids() == [id],
                "ASR marker {marker} is not atomic"
            );
        }
        for &id in &config.eos_token_id {
            ensure!(raw.id_to_token(id).is_some(), "ASR EOS is absent from tokenizer");
        }
        let decoded_token_bytes = raw
            .get_vocab(true)
            .keys()
            .map(String::len)
            .max()
            .context("ASR tokenizer is empty")?
            .checked_mul(3)
            .context("ASR text extent overflow")?;
        Ok(Self {
            tokenizer,
            vocabulary: config.text_config.vocab_size,
            positions: config.text_config.backbone.max_position_embeddings,
            audio_token: config.audio_token_id,
            decoded_token_bytes,
        })
    }

    /// The selected checkpoint's template owns role boundaries. The processor
    /// expands its single audio marker, then adds the optional assistant prefix.
    pub fn prompt(&self, audio_rows: usize, forced_language: Option<&str>, prompt: Option<&str>) -> Result<Vec<U24>> {
        ensure!(
            (1..=390).contains(&audio_rows),
            "ASR audio rows outside short-form bounds"
        );
        let prompt = prompt.unwrap_or("");
        ensure!(prompt.len() <= 4096, "ASR prompt exceeds 4096 UTF-8 bytes");
        let forced = forced_language.map(language).transpose()?;
        let mut rendered = self.tokenizer.render_processor_context(&json!({
            "messages":[{"role":"system","content":prompt},
                {"role":"user","content":[{"type":"audio"}]}],
            "add_generation_prompt":true,
        }))?;
        ensure!(
            rendered.matches("<|audio_pad|>").count() == 1,
            "ASR template/prompt must render exactly one audio placeholder"
        );
        rendered = rendered.replacen("<|audio_pad|>", &"<|audio_pad|>".repeat(audio_rows), 1);
        if let Some(forced) = forced {
            rendered.push_str(&format!("language {forced}<asr_text>"));
        }
        let tokens = self.tokenizer.encode(&rendered)?;
        ensure!(
            !tokens.is_empty()
                && tokens.len() < self.positions
                && tokens.iter().all(|id| (id.get() as usize) < self.vocabulary),
            "ASR prompt exceeds decoder context/vocabulary"
        );
        ensure!(
            tokens.iter().filter(|id| id.get() == self.audio_token).count() == audio_rows,
            "ASR placeholder count disagrees with encoded audio"
        );
        Ok(tokens)
    }

    pub(super) fn decoded_token_bytes(&self) -> usize {
        self.decoded_token_bytes
    }

    pub fn decode(&self, ids: &[u32], forced_language: Option<&str>) -> Result<ParsedOutput> {
        ensure!(
            ids.iter().all(|&id| (id as usize) < self.vocabulary),
            "ASR output token exceeds vocabulary"
        );
        let raw = self
            .tokenizer
            .raw_tokenizer()
            .decode(ids, true)
            .map_err(|e| anyhow::anyhow!(e))?;
        if let Some(forced) = forced_language {
            // The marker was in the input, so the generated suffix is plain text.
            return Ok(ParsedOutput {
                text: raw.trim().to_owned(),
                language: Some(language(forced)?.to_owned()),
            });
        }
        Ok(parse_output(&raw))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn language_and_output_boundaries() -> Result<()> {
        assert_eq!(language("TH")?, "Thai");
        assert_eq!(language("english")?, "English");
        assert!(language(" en").is_err());
        assert!(language("xx").is_err());
        assert_eq!(
            parse_output("language Thai<asr_text> สวัสดี "),
            ParsedOutput {
                text: "สวัสดี".into(),
                language: Some("Thai".into())
            }
        );
        assert_eq!(
            parse_output("language None<asr_text>"),
            ParsedOutput {
                text: String::new(),
                language: None
            }
        );
        assert_eq!(
            parse_output("language English<asr_text> literal <asr_text> remains").text,
            "literal <asr_text> remains"
        );
        assert_eq!(parse_output("plain transcript").text, "plain transcript");
        for header in ["language", "Language English", "assistant\nlanguage Thai"] {
            assert_eq!(parse_output(header).text, "");
        }
        assert_eq!(parse_output("languages are varied").text, "languages are varied");
        Ok(())
    }
}
