use super::{
    ArchiveMetadata,
    Document,
    MetadataError,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use serde::{
    Deserialize,
    Serialize,
    de::DeserializeOwned,
};
use serde_json::Value;
use std::{
    borrow::Cow,
    collections::BTreeMap,
    rc::Rc,
};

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

    /// Read the persisted native record, not an attached sidecar or a literal config.
    pub fn read_native(source: &crate::SourceArchive<'_>) -> Result<Self> {
        let saved = source.saved_state()?;
        let Some(NativeDocument::TransformerConfig(record)) =
            NativeDocument::find(&saved.metadata, Self::MODEL_CONFIG)?
        else {
            anyhow::bail!(
                "missing model_config metadata: native checkpoints require {}",
                Self::KEY
            );
        };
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

/// Host keys are literal documents, except that a transformer envelope also
/// supplies a config. Resolve the name before parsing any opaque host string.
pub(super) enum NativeDocument<'a> {
    Literal(&'a str),
    TransformerConfig(&'a str),
}

impl<'a> NativeDocument<'a> {
    pub(super) fn find(host: &'a BTreeMap<String, Rc<str>>, name: &str) -> Result<Option<Self>, MetadataError> {
        let literal = host.get(name);
        if name == TransformerCheckpointRecord::MODEL_CONFIG
            && let Some(record) = host.get(TransformerCheckpointRecord::KEY)
        {
            if literal.is_some() {
                return Err(MetadataError::Conflict { name: name.into() });
            }
            return Ok(Some(Self::TransformerConfig(record)));
        }
        Ok(literal.map(|s| Self::Literal(s)))
    }

    pub(super) fn deserialize<T: DeserializeOwned>(self) -> Result<T> {
        Ok(match self {
            Self::Literal(record) => serde_json::from_str(record)?,
            Self::TransformerConfig(record) => {
                serde_json::from_value(TransformerCheckpointRecord::decode(record)?.config)?
            }
        })
    }

    /// Only a validated output envelope can replace the original JSON sidecar.
    /// Typed documents and literal host keys are never silently superseded.
    pub(super) fn for_export(
        metadata: &'a ArchiveMetadata,
        host: &'a BTreeMap<String, Rc<str>>,
    ) -> Result<Cow<'a, ArchiveMetadata>> {
        let name = TransformerCheckpointRecord::MODEL_CONFIG;
        let mut selected = Cow::Borrowed(metadata);
        if let Some(Self::TransformerConfig(record)) = Self::find(host, name)?
            && matches!(metadata.documents.get(name), Some(Document::Json(_)))
        {
            TransformerCheckpointRecord::decode(record)?;
            selected.to_mut().documents.remove(name);
        }
        Ok(selected)
    }
}
