//! Typed metadata is independent of the tensor container. Native checkpoint
//! manifests and arbitrary third-party strings remain separate and opaque.
use super::SourceArchive;
pub(super) mod de;
mod sizes;
mod transformer;
mod value;
use anyhow::{
    Context,
    ensure,
};
use serde::{
    Deserialize,
    Serialize,
    de::DeserializeOwned,
};
use serde_json::Value;
pub use sizes::MetadataSizes;
use std::{
    collections::BTreeMap,
    fmt,
    rc::Rc,
};
pub use transformer::{
    SamplingHints,
    TransformerCheckpointRecord,
};
pub use value::{
    MetadataArray,
    MetadataValue,
};

/// Original weight conventions, not the container currently holding the bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetadataSource {
    #[default]
    Safetensors,
    Gguf,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
enum Document {
    Json(Rc<MetadataValue>),
    Typed(Rc<MetadataValue>),
}

/// Portable, source-tagged metadata. Flat header keys retain their spelling.
/// Named documents retain whether widths were inferred from JSON or declared.
/// Neither kind can override an existing namespace or a native document.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArchiveMetadata {
    pub source: MetadataSource,
    pub values: Rc<BTreeMap<Box<str>, MetadataValue>>,
    pub(crate) bindings: Rc<crate::StateAliases>,
    documents: BTreeMap<Box<str>, Document>,
}

impl ArchiveMetadata {
    pub(crate) const KEY: &str = "clumsy.metadata.v1";

    pub fn document(&self, name: &str) -> Option<&MetadataValue> {
        match self.documents.get(name)? {
            Document::Json(v) | Document::Typed(v) => Some(v),
        }
    }

    fn namespace(&self, name: &str) -> bool {
        if self.source != MetadataSource::Gguf {
            return false;
        }
        if name.is_empty() {
            return true;
        }
        let prefix = format!("{name}.").into_boxed_str();
        self.values
            .range(prefix.clone()..)
            .next()
            .is_some_and(|(key, _)| key.starts_with(prefix.as_ref()))
    }

    fn check_name(&self, name: &str, host: &BTreeMap<String, Rc<str>>) -> Result<(), MetadataError> {
        if self.namespace(name)
            || host.contains_key(name)
            || (name == TransformerCheckpointRecord::MODEL_CONFIG
                && host.contains_key(TransformerCheckpointRecord::KEY))
        {
            return Err(MetadataError::Conflict { name: name.into() });
        }
        Ok(())
    }

    fn attach(
        &mut self,
        name: &str,
        document: Document,
        host: &BTreeMap<String, Rc<str>>,
    ) -> Result<(), MetadataError> {
        self.check_name(name, host)?;
        if self.documents.contains_key(name) {
            return Err(MetadataError::Conflict { name: name.into() });
        }
        self.documents.insert(name.into(), document);
        Ok(())
    }

    pub(crate) fn attach_typed(
        &mut self,
        name: &str,
        value: MetadataValue,
        host: &BTreeMap<String, Rc<str>>,
    ) -> Result<(), MetadataError> {
        self.attach(name, Document::Typed(Rc::new(value)), host)
    }

    fn check_documents(&self, host: &BTreeMap<String, Rc<str>>) -> Result<(), MetadataError> {
        self.documents.keys().try_for_each(|key| self.check_name(key, host))
    }

    pub(crate) fn encode(&self, host: &BTreeMap<String, Rc<str>>) -> crate::Result<Option<String>> {
        // A transformer export supplies its selected config in the native
        // record. The input HF sidecar is not a second output configuration.
        let config = TransformerCheckpointRecord::MODEL_CONFIG;
        if let Some(record) = host.get(TransformerCheckpointRecord::KEY)
            && matches!(self.documents.get(config), Some(Document::Json(_)))
        {
            TransformerCheckpointRecord::model_config(record)?;
            let mut selected = self.clone();
            selected.documents.remove(config);
            return selected.encode(host);
        }
        if self == &Self::default() {
            return Ok(None);
        }
        self.check_documents(host)?;
        let encoded = serde_json::to_string(self)?;
        // In particular, do not publish nested documents beyond the reader's depth limit.
        serde_json::from_str::<Self>(&encoded)?;
        Ok(Some(encoded))
    }
}

/// Distinguishes an absent document/required GGUF field, an attempted override,
/// and a present document that cannot be interpreted as the requested type.
#[derive(Debug)]
pub enum MetadataError {
    Missing { name: Box<str> },
    Conflict { name: Box<str> },
    Invalid { name: Box<str>, source: anyhow::Error },
}
impl MetadataError {
    pub(super) fn invalid(name: &str, source: impl Into<anyhow::Error>) -> Self {
        Self::Invalid {
            name: name.into(),
            source: source.into(),
        }
    }
}
impl fmt::Display for MetadataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing { name } => write!(f, "missing {name} metadata"),
            Self::Conflict { name } => write!(f, "metadata attachment conflicts with archive metadata: {name}"),
            Self::Invalid { name, source } => write!(f, "invalid {name} metadata: {source}"),
        }
    }
}
impl std::error::Error for MetadataError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Invalid { source, .. } => Some(source.as_ref()),
            _ => None,
        }
    }
}
enum NativeDocument {
    Literal(Rc<str>),
    TransformerConfig(Rc<str>),
}
impl SourceArchive<'_> {
    /// Borrow the same typed inventory persisted by native exports and blocks.
    pub fn metadata(&self) -> &ArchiveMetadata {
        &self.metadata
    }

    pub(super) fn read_metadata(&mut self) -> crate::Result<()> {
        let key = ArchiveMetadata::KEY;
        let mut encoded = self
            .index_metadata
            .remove(key)
            .map(|v| match v {
                Value::String(s) => Ok(s),
                _ => anyhow::bail!("expected string for {key}"),
            })
            .transpose()?;
        for shard in &mut self.shards {
            if let Some(value) = shard.metadata.remove(key) {
                ensure!(encoded.replace(value).is_none(), "duplicate {key}");
            }
        }
        if let Some(encoded) = encoded {
            self.metadata = self.resolve_metadata(serde_json::from_str(&encoded).context("parse archive metadata")?)?;
        }
        Ok(())
    }

    pub(super) fn resolve_metadata(&self, mut metadata: ArchiveMetadata) -> crate::Result<ArchiveMetadata> {
        ensure!(
            metadata.source == MetadataSource::Gguf || (metadata.values.is_empty() && metadata.bindings.is_empty()),
            "unexpected flat header or bindings"
        );
        for (alias, target) in Rc::make_mut(&mut metadata.bindings) {
            ensure!(!self.tensors.contains_key(alias), "ambiguous weight binding: {alias}");
            *target = self.tensor_entry(target)?.0.clone();
        }
        if metadata.source == MetadataSource::Gguf || !metadata.documents.is_empty() {
            let host = self.native_state()?;
            ensure!(
                metadata.source != MetadataSource::Gguf || host.is_some(),
                "GGUF weights require a logical schema"
            );
            metadata.check_documents(host.as_ref().map_or(&BTreeMap::new(), |s| &s.metadata))?;
        }
        Ok(metadata)
    }

    fn native_state(&self) -> crate::Result<Option<Rc<crate::SavedState>>> {
        if self.has_schema(crate::STATE_METADATA_KEY) {
            Ok(Some(self.saved_state()?))
        } else if self.has_schema(crate::MODEL_METADATA_KEY) {
            Ok(Some(self.model_manifest()?.1))
        } else {
            Ok(None)
        }
    }

    fn embedded_document(&self, name: &str) -> Result<Option<NativeDocument>, MetadataError> {
        let Some(host) = self.host_documents(name)? else {
            return Ok(None);
        };
        let literal = host.metadata.get(name).cloned();
        if name == TransformerCheckpointRecord::MODEL_CONFIG
            && let Some(record) = host.metadata.get(TransformerCheckpointRecord::KEY)
        {
            if literal.is_some() {
                return Err(MetadataError::Conflict { name: name.into() });
            }
            return Ok(Some(NativeDocument::TransformerConfig(record.clone())));
        }
        Ok(literal.map(NativeDocument::Literal))
    }

    /// Attach a missing logical document without masking an embedded document or
    /// changing unrelated metadata. Reads and conflict checks resolve the same name.
    pub fn attach_metadata(&mut self, name: &str, document: Value) -> Result<(), MetadataError> {
        let host = self.host_documents(name)?;
        self.metadata.attach(
            name,
            Document::Json(Rc::new(document.into())),
            host.as_ref().map_or(&BTreeMap::new(), |s| &s.metadata),
        )
    }

    /// Attach a document whose numeric widths are explicit, not inferred.
    pub fn attach_typed_metadata(&mut self, name: &str, document: MetadataValue) -> Result<(), MetadataError> {
        let host = self.host_documents(name)?;
        self.metadata
            .attach_typed(name, document, host.as_ref().map_or(&BTreeMap::new(), |s| &s.metadata))
    }

    fn host_documents(&self, name: &str) -> Result<Option<Rc<crate::SavedState>>, MetadataError> {
        self.native_state().map_err(|e| MetadataError::invalid(name, e))
    }

    /// Read a named attached/native document, or a GGUF namespace (empty for the
    /// whole header), without reading weights. GGUF dotted suffixes are literal keys.
    pub fn deserialize_metadata<T: DeserializeOwned>(&self, name: &str) -> Result<T, MetadataError> {
        if self.metadata.namespace(name) {
            return de::header(&self.metadata.values, name);
        }
        let embedded = self.embedded_document(name)?;
        if let Some(document) = self.metadata.documents.get(name) {
            if embedded.is_some() {
                return Err(MetadataError::Conflict { name: name.into() });
            }
            return match document {
                Document::Json(value) => de::document(value, false),
                Document::Typed(value) => de::document(value, true),
            }
            .map_err(|e| MetadataError::invalid(name, e));
        }
        let document = embedded.ok_or_else(|| MetadataError::Missing { name: name.into() })?;
        match document {
            NativeDocument::TransformerConfig(record) => {
                let config =
                    TransformerCheckpointRecord::model_config(&record).map_err(|e| MetadataError::invalid(name, e))?;
                serde_json::from_value(config).map_err(|e| MetadataError::invalid(name, e))
            }
            NativeDocument::Literal(record) => {
                serde_json::from_str(&record).map_err(|e| MetadataError::invalid(name, e))
            }
        }
    }
}
