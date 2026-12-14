use anyhow::{
    Context,
    Result,
    ensure,
};
use serde::{
    Deserialize,
    Serialize,
};
use serde_json::Value;

/// Publisher hints, not request defaults. In particular, no `do_sample` hint
/// is different from an explicit request for greedy decoding.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct SamplingHints {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub do_sample: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
}

/// Native wire record that supplies the logical `model_config` document.
/// The archive knows the envelope; interpreting the config and applying generation
/// policy remain the model's responsibility.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TransformerCheckpointRecord {
    format_version: u32,
    pub config: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation_eos: Option<Box<[u32]>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling_hints: Option<SamplingHints>,
}
impl TransformerCheckpointRecord {
    pub const KEY: &str = "clumsy.transformer.v1";
    pub const MODEL_CONFIG: &str = "model_config";

    pub fn new(config: Value, generation_eos: Option<Box<[u32]>>, sampling_hints: Option<SamplingHints>) -> Self {
        Self {
            format_version: 1,
            config,
            generation_eos,
            sampling_hints,
        }
    }

    pub(super) fn model_config(record: &str) -> Result<Value> {
        Ok(Self::decode(record)?.config)
    }

    /// Read the persisted native record, not an attached sidecar or a literal config.
    pub fn read_native(source: &crate::SourceArchive<'_>) -> Result<Self> {
        let metadata = source.state_metadata()?;
        let record = metadata.get(Self::KEY).with_context(|| {
            format!(
                "missing model_config metadata: native checkpoints require {}",
                Self::KEY
            )
        })?;
        Self::decode(record)
    }

    fn decode(record: &str) -> Result<Self> {
        let record: Self = serde_json::from_str(record).context("parse transformer checkpoint metadata")?;
        ensure!(
            record.format_version == 1,
            "unsupported transformer checkpoint version {}",
            record.format_version
        );
        Ok(record)
    }
}
