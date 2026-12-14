//! Native HF Qwen3-ASR metadata and checked batch-one geometry.
// Adapted from Transformers 5.20.1 models/qwen3_asr/configuration_qwen3_asr.py
// and modeling_qwen3_asr.py.
// Copyright 2026 The HuggingFace Inc. team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: typed metadata, checked geometry and byte extents, and equivalent
// integer audio-length arithmetic for complete convolution chunks.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::Result;
use serde::{
    Deserialize,
    Serialize,
};

fn yes() -> bool {
    true
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct AudioConfig {
    pub model_type: String,
    pub num_mel_bins: usize,
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub downsample_hidden_size: usize,
    pub output_dim: usize,
    pub n_window: usize,
    pub n_window_infer: usize,
    pub max_position_embeddings: usize,
    pub activation_function: clumsy_nn::Activation,
    #[serde(default)]
    pub scale_embedding: bool,
    #[serde(default)]
    pub dropout: f32,
    #[serde(default)]
    pub attention_dropout: f32,
    #[serde(default)]
    pub activation_dropout: f32,
}

#[derive(Clone, Copy)]
pub(super) struct AudioBlock {
    pub width: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub activation: clumsy_nn::Activation,
    pub window_rows: usize,
}

impl AudioConfig {
    pub(super) fn block(&self) -> AudioBlock {
        AudioBlock {
            width: self.d_model,
            heads: self.encoder_attention_heads,
            intermediate: self.encoder_ffn_dim,
            activation: self.activation_function,
            // Each full 100-frame convolution chunk contributes 13 packed rows.
            window_rows: 13 * (self.n_window_infer / 100),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct TextConfig {
    pub model_type: String,
    pub vocab_size: usize,
    #[serde(flatten)]
    pub backbone: crate::qwen::dense::Config,
    #[serde(rename = "rope_parameters")]
    pub rope: crate::rotary::Rope,
    #[serde(default)]
    pub attention_dropout: f32,
    #[serde(default)]
    pub use_sliding_window: bool,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default = "yes")]
    pub tie_word_embeddings: bool,
}
impl TextConfig {
    fn standardize(fields: &mut serde_json::Map<String, serde_json::Value>) -> Result<()> {
        fields.entry("rms_norm_eps").or_insert(serde_json::json!(1e-6));
        crate::rotary::standardize(fields, &crate::qwen::dense::ROPE)
    }
}

/// Native `audio_config` / `text_config` layout. Original `thinker.*` exports
/// and forced-alignment heads are different model contracts.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Config {
    pub model_type: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub audio_config: AudioConfig,
    pub text_config: TextConfig,
    pub audio_token_id: u32,
    pub pad_token_id: u32,
    #[serde(deserialize_with = "crate::pretrained::one_or_many")]
    pub eos_token_id: Box<[u32]>,
    #[serde(default = "yes")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub dtype: Option<String>,
    #[serde(default)]
    pub torch_dtype: Option<String>,
}
impl Config {
    pub fn from_json(mut value: serde_json::Value) -> Result<Self> {
        ensure!(
            value.is_object() && value.get("thinker_config").is_none(),
            "ASR requires the native HF audio_config/text_config layout"
        );
        TextConfig::standardize(
            value
                .get_mut("text_config")
                .and_then(|v| v.as_object_mut())
                .context("expected ASR text_config")?,
        )?;
        serde_json::from_value(value).context("parsing native Qwen3-ASR configuration")
    }
    pub(super) fn supports(&self) -> Result<()> {
        let a = &self.audio_config;
        let t = &self.text_config;
        ensure!(
            self.model_type == "qwen3_asr" && a.model_type == "qwen3_asr_encoder" && t.model_type == "qwen3",
            "unsupported Qwen3-ASR model types"
        );
        ensure!(
            self.architectures.is_empty()
                || self
                    .architectures
                    .iter()
                    .any(|s| s == "Qwen3ASRForConditionalGeneration"),
            "ASR requires Qwen3ASRForConditionalGeneration"
        );
        ensure!(
            a.num_mel_bins == 128 && a.n_window == 50,
            "ASR requires 128 mel bins and 100-frame chunks"
        );
        ensure!(
            !a.scale_embedding && a.dropout == 0. && a.attention_dropout == 0. && a.activation_dropout == 0.,
            "unsupported ASR audio scaling/dropout policy"
        );
        ensure!(
            t.attention_dropout == 0. && !t.use_sliding_window && t.sliding_window.is_none(),
            "ASR requires full causal decoder attention"
        );
        ensure!(
            t.layer_types
                .as_ref()
                .is_none_or(|types| types.len() == t.backbone.num_hidden_layers
                    && types.iter().all(|kind| kind == "full_attention")),
            "unsupported ASR decoder layer types"
        );
        ensure!(
            self.tie_word_embeddings && t.tie_word_embeddings,
            "ASR requires tied text embeddings/output"
        );
        ensure!(
            self.dtype
                .iter()
                .chain(self.torch_dtype.iter())
                .all(|s| s == "bfloat16"),
            "ASR weights must be BF16"
        );
        crate::qwen::dense::ROPE.runs(t.rope.rope_type)
    }
}

/// Three stride-two convolutions are independent for each full 100-frame chunk.
pub fn audio_rows(valid_frames: usize) -> Result<usize> {
    (valid_frames / 100)
        .checked_mul(13)
        .and_then(|n| n.checked_add((valid_frames % 100).div_ceil(8)))
        .context("ASR audio row extent overflow")
}

pub(super) fn bytes(shape: &[usize], width: u64) -> Result<u64> {
    shape
        .iter()
        .try_fold(width, |bytes, &n| bytes.checked_mul(n as u64))
        .filter(|&bytes| bytes <= isize::MAX as u64)
        .context("ASR tensor extent overflow")
}
pub(super) fn add(parts: &[u64]) -> Result<u64> {
    parts
        .iter()
        .try_fold(0u64, |sum, &v| sum.checked_add(v))
        .filter(|&bytes| bytes <= isize::MAX as u64)
        .context("ASR backing extent overflow")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[clumsy_compute_macros::test]
    async fn audio_heads_are_checked_by_the_encoder_not_the_config_reader() -> Result<()> {
        let config = Config::from_json(serde_json::json!({
            "model_type":"qwen3_asr", "audio_token_id":2, "pad_token_id":0, "eos_token_id":1,
            "audio_config":{"model_type":"qwen3_asr_encoder","num_mel_bins":128,"d_model":8,
                "encoder_layers":1,"encoder_attention_heads":0,"encoder_ffn_dim":16,
                "downsample_hidden_size":4,"output_dim":8,"n_window":50,"n_window_infer":100,
                "max_position_embeddings":16,"activation_function":"gelu"},
            "text_config":{"model_type":"qwen3","vocab_size":32,"hidden_size":8,"intermediate_size":16,
                "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,
                "max_position_embeddings":32,"hidden_act":"silu"}
        }))?;
        let variables = clumsy_nn::VarBuilder::from_store(
            clumsy_nn::VarStore::new(),
            clumsy_nn::DType::BF16,
            clumsy_nn::Device::Cpu,
        );
        let error = super::super::encoder::Encoder::load(variables, &config.audio_config)
            .await
            .err()
            .context("encoder accepted zero heads")?;
        assert!(error.to_string().contains("audio attention heads"), "{error:#}");
        Ok(())
    }

    #[test]
    fn text_decoder_matches_the_asr_rotary_oracle() -> Result<()> {
        let reference: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/rope_oracle.json"))?;
        for (name, probe) in reference["probes"]["qwen3_asr"].as_object().context("ASR probes")? {
            let mut json = reference["geometry"]["qwen3_asr"].clone();
            json["model_type"] = "qwen3".into();
            json["hidden_act"] = "silu".into();
            let object = json.as_object_mut().unwrap();
            object.extend(probe["members"].as_object().unwrap().clone());
            TextConfig::standardize(object)?;
            let parsed = serde_json::from_value::<TextConfig>(json);
            if name == "null_object_base" {
                assert!(parsed.is_err());
                continue;
            }
            let config = parsed?;
            assert_eq!(config.backbone.rms_norm_eps, 1e-6);
            let saved = serde_json::to_value(&config)?;
            assert!(
                saved.get("backbone").is_none()
                    && saved.get("rope_theta").is_none()
                    && saved.get("rope_scaling").is_none()
            );
            assert_eq!(
                saved["rope_parameters"]["rope_theta"].as_f64(),
                probe["rope_parameters"]["rope_theta"].as_f64(),
                "{name}"
            );
            let f = crate::rotary::Frequencies::from_config(
                &crate::qwen::dense::ROPE,
                &config.rope,
                config.backbone.head_dim,
            )?;
            let bits: Vec<u32> = serde_json::from_value(probe["inv_freq"].clone())?;
            assert_eq!(f.inverse.len(), bits.len());
            for (actual, expected) in f.inverse.iter().zip(bits.into_iter().map(f32::from_bits)) {
                assert!((actual - expected).abs() <= expected * 1e-5, "{name}");
            }
        }
        Ok(())
    }
}
