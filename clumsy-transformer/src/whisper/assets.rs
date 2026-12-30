//! Processor coefficients and deterministic English decoding metadata.
// Adapted from Transformers 5.20.1 audio_utils.py, generation_whisper.py and
// tokenization_utils_base.py, tokenization_utils_tokenizers.py and
// tokenization_whisper.py. Copyright 2023 The HuggingFace Inc. team and the
// librosa & torchaudio authors; Copyright 2024 The HuggingFace Inc. team;
// Copyright 2020, 2022 The HuggingFace Inc. team.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: fixed Whisper Slaney geometry, checked metadata, bounded greedy
// English controls and explicit raw-token versus text decoding.
use super::Config;
use crate::audio;
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::Result;
use serde::Deserialize;
use tokenizers::{
    Decoder,
    Tokenizer,
    normalizers::replace::{
        Replace,
        ReplacePattern,
    },
};

/// The supported short-form processor contract. As in the upstream processor,
/// the mel bank is constructed from these settings, not an obsolete serialized
/// `mel_filters` field that older checkpoint configurations sometimes contain.
#[derive(Clone, Debug, Deserialize)]
pub struct ProcessorConfig {
    pub feature_extractor_type: String,
    pub feature_size: usize,
    pub sampling_rate: usize,
    pub hop_length: usize,
    pub n_fft: usize,
    pub chunk_length: usize,
    pub padding_side: String,
    pub padding_value: f64,
    #[serde(default)]
    pub n_samples: Option<usize>,
    #[serde(default)]
    pub nb_max_frames: Option<usize>,
    #[serde(default)]
    pub dither: f64,
}
impl ProcessorConfig {
    pub fn from_json(value: serde_json::Value) -> Result<Self> {
        let config: Self = serde_json::from_value(value).context("parsing Whisper processor configuration")?;
        config.validate()?;
        Ok(config)
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.feature_extractor_type == "WhisperFeatureExtractor",
            "expected WhisperFeatureExtractor"
        );
        ensure!(
            matches!(self.feature_size, 80 | 128),
            "Whisper frontend supports 80 or 128 mel filters"
        );
        ensure!(
            self.sampling_rate == audio::SAMPLE_RATE
                && self.hop_length == audio::HOP_LENGTH
                && self.n_fft == audio::N_FFT
                && self.chunk_length == audio::MAX_SAMPLES / audio::SAMPLE_RATE,
            "Whisper requires 16 kHz, FFT 400, hop 160 and a 30-second chunk"
        );
        ensure!(
            self.padding_side == "right" && self.padding_value == 0.0 && self.dither == 0.0,
            "Whisper requires right zero padding and no dither"
        );
        ensure!(
            self.n_samples.is_none_or(|n| n == audio::MAX_SAMPLES)
                && self.nb_max_frames.is_none_or(|n| n == audio::FEATURE_FRAMES),
            "Whisper processor frame/sample limits disagree"
        );
        Ok(())
    }
}

pub use crate::audio::mel_filters;

#[derive(Clone, Debug, Deserialize)]
pub(super) struct Generation {
    pub decoder_start_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub no_timestamps_token_id: u32,
    pub is_multilingual: bool,
    pub suppress_tokens: Vec<u32>,
    pub begin_suppress_tokens: Vec<u32>,
    #[serde(default)]
    pub forced_decoder_ids: Option<Vec<(usize, u32)>>,
    #[serde(default)]
    pub return_timestamps: bool,
}
impl Generation {
    pub fn from_json(config: &serde_json::Value, generation: serde_json::Value) -> Result<Self> {
        for (name, metadata) in [("model", config), ("generation", &generation)] {
            for control in ["task", "language"] {
                ensure!(
                    metadata.get(control).is_none_or(serde_json::Value::is_null),
                    "Whisper {name} metadata contains an unsupported explicit {control} control"
                );
            }
        }
        // HF Whisper derives `do_sample` and `temperature` from its `temperature` argument, applies
        // suppression and forced decoder IDs itself, and passes 3-D audio features, so the
        // encoder-input penalties never act. Every control in `GreedyControls` reaches the shared
        // generator and must be inactive here.
        crate::pretrained::GreedyControls::require(&generation, "Whisper")?;
        // HF Whisper checks segment thresholds after each decode. `compression_ratio_threshold` only requests a retry
        // at the next value of the `temperature` argument, which this single-temperature transcriber never has, so it
        // is not read. A log-probability threshold needs per-step scores and the caller's temperature (Transformers
        // 5.20.1 raises without them), and with `no_speech_threshold` it can drop a silent segment and return no text.
        for field in ["no_speech_threshold", "logprob_threshold"] {
            ensure!(
                generation.get(field).is_none_or(serde_json::Value::is_null),
                "unsupported Whisper generation field {field}: segment fallback and skipping are not implemented"
            );
        }
        let mut controls: Self = serde_json::from_value(generation).context("parsing Whisper generation controls")?;
        if controls.forced_decoder_ids.is_none() {
            controls.forced_decoder_ids = config
                .get("forced_decoder_ids")
                .map(|value| serde_json::from_value(value.clone()))
                .transpose()
                .context("parsing legacy Whisper forced decoder controls")?
                .flatten();
        }
        ensure!(
            controls
                .forced_decoder_ids
                .as_ref()
                .is_none_or(|ids| ids.is_empty() || ids.as_slice() == [(1, controls.no_timestamps_token_id)]),
            "unsupported Whisper forced decoder tokens; English no-timestamps controls are required"
        );
        Ok(controls)
    }

    pub fn validate(&self, config: &Config, tokenizer: &Tokenizer) -> Result<()> {
        ensure!(
            !self.is_multilingual && !self.return_timestamps,
            "Whisper transcription currently supports English-only checkpoints without timestamps"
        );
        ensure!(
            self.decoder_start_token_id == config.decoder_start_token_id
                && self.eos_token_id == config.eos_token_id
                && self.pad_token_id == config.pad_token_id,
            "Whisper generation and model control tokens disagree"
        );
        ensure!(
            config.vocab_size == tokenizer.get_vocab_size(true),
            "Whisper tokenizer vocabulary size disagrees with the model"
        );
        for (text, token) in [
            ("<|startoftranscript|>", self.decoder_start_token_id),
            ("<|endoftext|>", self.eos_token_id),
            ("<|notimestamps|>", self.no_timestamps_token_id),
        ] {
            ensure!(
                tokenizer.token_to_id(text) == Some(token),
                "Whisper tokenizer is missing the expected {text} token identity"
            );
        }
        ensure!(
            (self.no_timestamps_token_id as usize) < config.vocab_size,
            "Whisper no-timestamps token is outside the vocabulary"
        );
        ensure!(
            self.suppress_tokens
                .iter()
                .chain(&self.begin_suppress_tokens)
                .all(|&id| (id as usize) < config.vocab_size),
            "Whisper suppression token is outside the vocabulary"
        );
        ensure!(
            !self.suppress_tokens.contains(&self.eos_token_id),
            "Whisper EOS cannot be permanently suppressed"
        );
        ensure!(
            self.forced_decoder_ids
                .as_ref()
                .is_none_or(|ids| ids.is_empty() || ids.as_slice() == [(1, self.no_timestamps_token_id)]),
            "unsupported Whisper forced decoder tokens; English no-timestamps controls are required"
        );
        Ok(())
    }
    pub fn prefix(&self) -> [u32; 2] {
        [self.decoder_start_token_id, self.no_timestamps_token_id]
    }

    pub fn next(&self, scores: &[f32], first: bool) -> Result<u32> {
        ensure!(
            scores.iter().all(|value| value.is_finite()),
            "Whisper produced non-finite logits"
        );
        let mut best = None;
        for (index, &score) in scores.iter().enumerate() {
            let id = u32::try_from(index).context("Whisper vocabulary exceeds u32")?;
            if self.suppress_tokens.contains(&id) || (first && self.begin_suppress_tokens.contains(&id)) {
                continue;
            }
            // Torch argmax chooses the lowest index on a tie.
            if best.is_none_or(|(_, previous)| score > previous) {
                best = Some((id, score));
            }
        }
        best.map(|(id, _)| id)
            .context("all Whisper vocabulary tokens are suppressed")
    }
}

pub(super) fn decode(tokenizer: &Tokenizer, ids: &[u32], cleanup: bool) -> Result<String> {
    // Whisper removes timestamp text after byte-level decoding. Removing IDs
    // first can incorrectly join UTF-8 fragments across an intervening timestamp.
    let text = tokenizer.decode(ids, true).map_err(|e| anyhow::anyhow!(e))?;
    let text = if cleanup {
        text.replace(" .", ".")
            .replace(" ?", "?")
            .replace(" !", "!")
            .replace(" ,", ",")
            .replace(" ' ", "'")
            .replace(" n't", "n't")
            .replace(" 'm", "'m")
            .replace(" 's", "'s")
            .replace(" 've", "'ve")
            .replace(" 're", "'re")
    } else {
        text
    };
    let timestamps =
        Replace::new(ReplacePattern::Regex(r"<\|(\d+\.\d+)\|>".into()), "").map_err(|e| anyhow::anyhow!(e))?;
    timestamps.decode(vec![text]).map_err(|e| anyhow::anyhow!(e))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hf_generation_controls_are_rejected_not_dropped() -> Result<()> {
        let base = serde_json::json!({"decoder_start_token_id":4,"eos_token_id":2,
            "pad_token_id":2,"no_timestamps_token_id":5,"is_multilingual":false,
            "suppress_tokens":[],"begin_suppress_tokens":[]});
        let parse = |field: &str, value: serde_json::Value| {
            let mut generation = base.clone();
            generation[field] = value;
            Generation::from_json(&serde_json::json!({}), generation)
        };
        // The encoder-input penalties are inert for Whisper's audio features, and the compression
        // threshold only asks for a retry at a second temperature.
        for (field, value) in [
            ("repetition_penalty", serde_json::json!(1)),
            ("num_beams", serde_json::json!(1)),
            ("bad_words_ids", serde_json::Value::Null),
            ("do_sample", serde_json::json!(true)),
            ("temperature", serde_json::json!(0.7)),
            ("max_length", serde_json::json!(448)),
            ("encoder_repetition_penalty", serde_json::json!(1.3)),
            ("encoder_no_repeat_ngram_size", serde_json::json!(3)),
            ("compression_ratio_threshold", serde_json::json!(2.4)),
            ("logprob_threshold", serde_json::Value::Null),
            ("no_speech_threshold", serde_json::Value::Null),
            ("stop_strings", serde_json::json!([])),
            ("token_healing", serde_json::json!(false)),
        ] {
            parse(field, value).with_context(|| field.to_owned())?;
        }
        for (field, value) in [
            ("repetition_penalty", serde_json::json!(1.3)),
            ("num_beams", serde_json::json!(5)),
            ("no_repeat_ngram_size", serde_json::json!(3)),
            ("min_length", serde_json::json!(4)),
            ("min_new_tokens", serde_json::json!(1)),
            ("forced_bos_token_id", serde_json::json!(4)),
            ("forced_eos_token_id", serde_json::json!(2)),
            ("bad_words_ids", serde_json::json!([[3]])),
            ("no_speech_threshold", serde_json::json!(0.6)),
            ("logprob_threshold", serde_json::json!(-1.0)),
            ("stop_strings", serde_json::json!(["."])),
            ("max_time", serde_json::json!(5.0)),
            ("token_healing", serde_json::json!(true)),
            ("penalty_alpha", serde_json::json!(0.6)),
            ("constraints", serde_json::json!([])),
            ("force_words_ids", serde_json::json!([[3]])),
            ("dola_layers", serde_json::json!("low")),
        ] {
            let error = parse(field, value).err().with_context(|| format!("accepted {field}"))?;
            assert!(format!("{error:#}").contains(field), "{field}: {error:#}");
        }
        Ok(())
    }
    #[test]
    fn saved_generation_controls_are_not_discarded() -> Result<()> {
        let generation = serde_json::json!({"decoder_start_token_id":4,"eos_token_id":2,
            "pad_token_id":2,"no_timestamps_token_id":5,"is_multilingual":false,
            "suppress_tokens":[],"begin_suppress_tokens":[]});
        assert_eq!(
            Generation::from_json(&serde_json::json!({}), generation.clone())?.prefix(),
            [4, 5]
        );
        for metadata in ["model", "generation"] {
            for (field, value) in [("task", "translate"), ("language", "fr")] {
                let mut config = serde_json::json!({});
                let mut controls = generation.clone();
                if metadata == "model" {
                    config[field] = value.into();
                } else {
                    controls[field] = value.into();
                }
                assert!(Generation::from_json(&config, controls).is_err(), "{metadata}.{field}");
            }
        }
        assert!(Generation::from_json(&serde_json::json!({"forced_decoder_ids":[[1,3]]}), generation.clone()).is_err());
        let legacy = Generation::from_json(&serde_json::json!({"forced_decoder_ids":[[1,5]]}), generation.clone())?;
        assert_eq!(legacy.forced_decoder_ids, Some(vec![(1, 5)]));
        let mut explicit = generation;
        explicit["forced_decoder_ids"] = serde_json::json!([[1, 5]]);
        assert!(Generation::from_json(&serde_json::json!({"forced_decoder_ids":[[1,3]]}), explicit).is_ok());
        Ok(())
    }

    #[test]
    #[ignore = "requires the independently generated Whisper serving tokenizer"]
    fn timestamps_are_filtered_after_byte_decoding() -> Result<()> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/generated/whisper-serving/tokenizer.json");
        let tokenizer = Tokenizer::from_file(path).map_err(|e| anyhow::anyhow!(e))?;
        assert_eq!(decode(&tokenizer, &[127, 50363, 102], false)?, "��");
        assert_eq!(decode(&tokenizer, &[27, 91, 16, 13, 1954, 91, 29], false)?, "");
        let text = tokenizer
            .encode("a . b <|١.٢٣|>", false)
            .map_err(|e| anyhow::anyhow!(e))?;
        assert_eq!(decode(&tokenizer, text.get_ids(), false)?, "a . b ");
        Ok(())
    }

    #[test]
    fn suppression_only_applies_to_its_intended_steps() -> Result<()> {
        let generation = Generation {
            decoder_start_token_id: 4,
            eos_token_id: 2,
            pad_token_id: 2,
            no_timestamps_token_id: 5,
            is_multilingual: false,
            suppress_tokens: vec![0],
            begin_suppress_tokens: vec![2],
            forced_decoder_ids: None,
            return_timestamps: false,
        };
        assert_eq!(generation.next(&[9.0, 2.0, 4.0, 2.0], true)?, 1);
        assert_eq!(generation.next(&[9.0, 2.0, 4.0, 2.0], false)?, 2);
        assert!(generation.next(&[f32::NAN], false).is_err());
        assert!(generation.next(&[], false).is_err());
        Ok(())
    }
}
