//! Checkpoint settings and token controls for the 12 Hz Qwen3-TTS generators.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::Result;
use serde::{
    Deserialize,
    Serialize,
};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct StackConfig {
    pub model_type: String,
    pub vocab_size: usize,
    #[serde(flatten)]
    pub backbone: crate::qwen::dense::Config,
    pub num_code_groups: usize,
    #[serde(default)]
    pub attention_dropout: f32,
    #[serde(default)]
    pub use_sliding_window: bool,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(rename = "rope_parameters")]
    pub rope: crate::rotary::Rope,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}
impl StackConfig {
    fn supports(&self, model_type: &str) -> Result<()> {
        ensure!(self.model_type == model_type, "unsupported TTS stack model_type");
        ensure!(self.num_code_groups == 16, "12 Hz TTS requires sixteen codebooks");
        ensure!(!self.tie_word_embeddings, "TTS requires untied output weights");
        ensure!(
            self.attention_dropout == 0. && !self.use_sliding_window && self.sliding_window.is_none(),
            "TTS requires full causal inference attention"
        );
        if let Some(types) = &self.layer_types {
            ensure!(
                types.len() == self.backbone.num_hidden_layers && types.iter().all(|s| s == "full_attention"),
                "unsupported TTS layer types"
            );
        }
        super::super::ROPE.runs(self.rope.rope_type)
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Dialect {
    Disabled(bool),
    Language(String),
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct TalkerConfig {
    #[serde(flatten)]
    pub stack: StackConfig,
    pub text_hidden_size: usize,
    pub text_vocab_size: usize,
    pub code_predictor_config: StackConfig,
    pub codec_bos_id: u32,
    pub codec_eos_token_id: u32,
    pub codec_pad_id: u32,
    pub codec_think_id: u32,
    pub codec_nothink_id: u32,
    pub codec_think_bos_id: u32,
    pub codec_think_eos_id: u32,
    pub codec_language_id: BTreeMap<String, u32>,
    pub spk_id: BTreeMap<String, u32>,
    pub spk_is_dialect: BTreeMap<String, Dialect>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    CustomVoice,
    VoiceDesign,
    Base,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct Config {
    pub model_type: String,
    pub tokenizer_type: String,
    pub tts_model_size: String,
    pub tts_model_type: ModelKind,
    pub im_start_token_id: u32,
    pub im_end_token_id: u32,
    pub assistant_token_id: u32,
    pub tts_bos_token_id: u32,
    pub tts_eos_token_id: u32,
    pub tts_pad_token_id: u32,
    pub talker_config: TalkerConfig,
    /// Omission and explicit null both select the default speaker geometry.
    #[serde(default, deserialize_with = "super::super::speaker::Config::deserialize_section")]
    pub speaker_encoder_config: super::super::speaker::Config,
}
impl Config {
    pub fn from_json(mut json: serde_json::Value) -> Result<Self> {
        let talker = json
            .get_mut("talker_config")
            .and_then(|v| v.as_object_mut())
            .context("expected talker_config")?;
        crate::rotary::standardize(talker, &super::super::ROPE)?;
        let predictor = talker
            .get_mut("code_predictor_config")
            .and_then(|v| v.as_object_mut())
            .context("expected code_predictor_config")?;
        crate::rotary::standardize(predictor, &super::super::ROPE)?;
        Ok(serde_json::from_value(json)?)
    }
    pub(in crate::qwen::qwen3_tts) fn supports(&self) -> Result<()> {
        ensure!(
            self.model_type == "qwen3_tts" && self.tokenizer_type == "qwen3_tts_tokenizer_12hz",
            "expected Qwen3-TTS 12 Hz metadata"
        );
        ensure!(
            matches!(self.tts_model_size.as_str(), "0b6" | "1b7")
                && (self.tts_model_type != ModelKind::VoiceDesign || self.tts_model_size == "1b7"),
            "expected 0.6B/1.7B CustomVoice or Base, or 1.7B VoiceDesign"
        );
        let c = &self.talker_config;
        ensure!(
            c.code_predictor_config.vocab_size == 2048 && c.stack.vocab_size == 3072,
            "unsupported 12 Hz codec/control vocabularies"
        );
        c.stack.supports("qwen3_tts_talker")?;
        c.code_predictor_config.supports("qwen3_tts_talker_code_predictor")
    }

    pub(in crate::qwen::qwen3_tts) fn check_prompt_controls(&self) -> Result<()> {
        let c = &self.talker_config;
        ensure!(
            [
                self.im_start_token_id,
                self.im_end_token_id,
                self.assistant_token_id,
                self.tts_bos_token_id,
                self.tts_eos_token_id,
                self.tts_pad_token_id
            ]
            .iter()
            .all(|&v| (v as usize) < c.text_vocab_size),
            "TTS text control outside vocabulary"
        );
        let controls = [
            c.codec_bos_id,
            c.codec_eos_token_id,
            c.codec_pad_id,
            c.codec_think_id,
            c.codec_nothink_id,
            c.codec_think_bos_id,
            c.codec_think_eos_id,
        ];
        ensure!(
            controls.iter().all(|&v| v >= 2048 && (v as usize) < c.stack.vocab_size),
            "TTS codec control outside control vocabulary"
        );
        ensure!(
            controls.iter().collect::<std::collections::BTreeSet<_>>().len() == controls.len(),
            "TTS controls must be distinct"
        );
        ensure!(
            !c.codec_language_id.is_empty()
                && if self.tts_model_type == ModelKind::CustomVoice {
                    !c.spk_id.is_empty()
                } else {
                    c.spk_id.is_empty()
                },
            "TTS language/preset metadata disagrees with model kind"
        );
        for (name, id) in c.spk_id.iter().chain(&c.codec_language_id) {
            ensure!(
                !name.is_empty() && name == &name.to_lowercase() && *id >= 2048 && (*id as usize) < c.stack.vocab_size,
                "invalid TTS speaker/language metadata"
            );
        }
        ensure!(
            c.spk_id.keys().eq(c.spk_is_dialect.keys()),
            "TTS speaker/dialect keys disagree"
        );
        for dialect in c.spk_is_dialect.values() {
            match dialect {
                Dialect::Disabled(false) => (),
                Dialect::Language(name) => ensure!(c.codec_language_id.contains_key(name), "unknown TTS dialect"),
                Dialect::Disabled(true) => anyhow::bail!("TTS dialect must name a language or be false"),
            }
        }
        Ok(())
    }
}
