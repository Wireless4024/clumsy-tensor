//! Transformer construction data inside the existing native state checkpoint.
//! Weights, aliases and codecs stay with NN; devices and lane policy are not saved.
use super::{
    AutoTransformerModel,
    EncodingOptions,
    ModelLoadOptions,
    ProjectionEncoding,
    TransformerConfig,
};
use crate::chat::{
    CHAT_METADATA_KEY,
    ChatAssets,
    ChatTokenizer,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Device,
    EncodingPolicy,
    ExportObserver,
    ExportOptions,
    ExportReport,
    ExportRequest,
    Result,
    SourceArchive,
    TransformerCheckpointRecord,
    U24,
    VarStore,
};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    path::Path,
    rc::Rc,
};

/// Captured with the weights, independently of request-level sampling policy.
#[derive(Clone, Default)]
pub(crate) struct GenerationMetadata {
    pub eos: Option<Box<[U24]>>,
    pub sampling: Option<crate::SamplingHints>,
}

/// Decode construction metadata before selecting lanes or acquiring tensor payloads.
pub(crate) fn read(source: &SourceArchive<'_>) -> Result<(TransformerConfig, GenerationMetadata)> {
    let record = TransformerCheckpointRecord::read_native(source)?;
    let config = TransformerConfig::from_json(record.config)?;
    let generation_eos = record
        .generation_eos
        .map(|ids| {
            crate::text_config::eos_ids(
                ids.into_iter().map(|id| id as usize),
                config.vocab_size(),
                "checkpoint EOS is outside the vocabulary",
            )
        })
        .transpose()?;
    Ok((
        config,
        GenerationMetadata {
            eos: generation_eos,
            sampling: record.sampling_hints,
        },
    ))
}

impl<'de> Deserialize<'de> for TransformerConfig {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::from_json(serde_json::Value::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}
impl TransformerConfig {
    /// Logical `model_config` document for [`SourceArchive::attach_metadata`] and
    /// [`SourceArchive::deserialize_metadata`]. Attach the complete HF config.json;
    /// a native archive projects the same document from its validated versioned record.
    /// This is model configuration, not the generation stop policy.
    pub const MODEL_CONFIG: &'static str = TransformerCheckpointRecord::MODEL_CONFIG;
    /// Save a self-describing single-file native checkpoint from a caller's store.
    /// Installs the versioned transformer record in the store's host metadata;
    /// all other metadata, aliases and codecs use the existing VarStore saver.
    /// Only the text model configuration is saved: no visual component, EOS
    /// override, chat assets or runtime settings. A loaded model saves its own
    /// training state with [`AutoTransformerModel::save_training_state`].
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "model.checkpoint.save"))]
    pub async fn save_with_state(&self, store: &VarStore, path: impl AsRef<Path>) -> Result<()> {
        store.put_metadata(
            TransformerCheckpointRecord::KEY,
            serde_json::to_string(&TransformerCheckpointRecord::new(
                self.checkpoint_json(false)?,
                None,
                None,
            ))?,
        )?;
        store.save(path).await
    }
}

/// Export inference weights with model-owned configuration and generation hints.
/// For full-parameter training use [`AutoTransformerModel::save_training_state`].
#[derive(Clone, Copy)]
pub enum TransformerExport<'a> {
    /// Native shards, including any loaded visual component and processor assets,
    /// but no tokenizer, template, device placement or lane state.
    Shards(ExportOptions),
    /// Fold LoRA factors into the base. See [`ExportRequest::Merge`] for arithmetic
    /// and limits. The report measures the effect of rounding for each weight.
    Merge(ExportOptions),
    /// Save updated projection masters in their deployment formats. A full
    /// file includes frozen weights and config; a trainable-only file is loaded
    /// through `ModelLoadOptions::qat_replacements` alongside its original GGUF.
    #[cfg(feature = "ggml")]
    Qat(clumsy_nn::QatExport),
    /// Export one portable chat-model file containing immutable weights, selected
    /// architecture/configuration, effective EOS and exact chat assets. Loaded
    /// visual weights and their processor assets use the same file. The path
    /// must not exist. No graph, runtime profile, lanes or training state is saved.
    /// Weight copying is bounded; host metadata is subject to the archive header
    /// limit. The loaded model's residency is unchanged by this operation.
    /// A projection recipe may encode dense BF16 attention and MLP matrices,
    /// including Qwen recurrent projections. Protected aliases retain the base.
    /// Encoder scratch is additional to the bounded copy buffer. Progress and
    /// cancellation work for both unchanged copies and selected encodings.
    Bundle {
        assets: &'a ChatAssets,
        buffer_bytes: usize,
        encoding: Option<&'a EncodingOptions>,
        observer: Option<&'a dyn ExportObserver>,
    },
}

impl AutoTransformerModel {
    /// Save a full-parameter training load as a self-describing single-file
    /// native checkpoint: the trained state with the model's configuration, its
    /// effective EOS override and any loaded visual component with its processor
    /// assets. LoRA and QAT loads are refused because their state holds only
    /// the trained factors or projections; the Merge and Qat export requests
    /// write those as standalone checkpoints.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "model.checkpoint.save_training"))]
    pub async fn save_training_state(&self, path: impl AsRef<Path>) -> Result<()> {
        let store = self.training.as_ref().context("model was not loaded for training")?;
        ensure!(
            !self.placement.trains_partial_state()?,
            "a LoRA or QAT training state holds only the trained factors or projections; \
             use TransformerExport::Merge or TransformerExport::Qat"
        );
        for (key, value) in self.checkpoint_metadata()? {
            store.put_metadata(key, &*value)?;
        }
        store.save(path).await
    }
    /// Load a native checkpoint without separate configuration. Supports file,
    /// indexed/sharded and borrowed-byte sources through the same archive owner.
    /// Schema/version/configuration errors fail before model construction.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "model.checkpoint.load"))]
    pub async fn from_checkpoint(source: SourceArchive<'_>, device: Device, options: ModelLoadOptions) -> Result<Self> {
        let (config, generation) = read(&source)?;
        Self::from_archive_in_namespace(
            config,
            source,
            device,
            options,
            crate::decoder::CacheNamespace::new(),
            generation,
        )
        .await
    }
    /// Write a native checkpoint to a directory (Shards or Merge) or new file
    /// (Bundle or Qat). Reload the returned path. Native checkpoints cannot
    /// represent imported tensorwide HF FP8; use [`ExportRequest::HfFp8`].
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "model.checkpoint.export"))]
    pub async fn export(&self, path: impl AsRef<Path>, request: TransformerExport<'_>) -> Result<ExportReport> {
        let mut metadata = match request {
            #[cfg(feature = "ggml")]
            TransformerExport::Qat(clumsy_nn::QatExport::TrainableOnly) => BTreeMap::new(),
            TransformerExport::Bundle { assets, .. } => self.bundle_metadata(assets)?,
            _ => self.checkpoint_metadata()?,
        };
        let select;
        let request = match request {
            TransformerExport::Shards(options) => ExportRequest::Shards {
                options,
                metadata: &metadata,
            },
            TransformerExport::Merge(options) => ExportRequest::Merge {
                options,
                metadata: &metadata,
            },
            #[cfg(feature = "ggml")]
            TransformerExport::Qat(mode) => ExportRequest::Qat {
                mode,
                metadata: &metadata,
            },
            TransformerExport::Bundle {
                buffer_bytes,
                encoding,
                observer,
                ..
            } => {
                let encoding = if let Some(options) = encoding {
                    let policy = self.config.projection_encoding(options)?;
                    metadata.insert(
                        ProjectionEncoding::METADATA_KEY.into(),
                        serde_json::to_string(&policy.metadata())?.into(),
                    );
                    select = move |info: &clumsy_nn::StateInfo| policy.decision(info);
                    EncodingPolicy::Custom(&select)
                } else {
                    EncodingPolicy::Copy
                };
                ExportRequest::File {
                    buffer_bytes,
                    metadata: &metadata,
                    encoding,
                    observer,
                }
            }
        };
        self.placement.export(path, request).await
    }
    fn bundle_metadata(&self, assets: &ChatAssets) -> Result<BTreeMap<String, Rc<str>>> {
        let tokenizer = ChatTokenizer::from_assets(assets).context("validate bundle chat assets")?;
        if let Some(images) = &self.image_input {
            images.validate_tokenizer(&tokenizer)?;
        }
        let mut metadata = self.checkpoint_metadata()?;
        metadata.insert(CHAT_METADATA_KEY.to_owned(), serde_json::to_string(assets)?.into());
        Ok(metadata)
    }
    fn checkpoint_metadata(&self) -> Result<BTreeMap<String, Rc<str>>> {
        let checkpoint = TransformerCheckpointRecord::new(
            self.config.checkpoint_json(self.image_input.is_some())?,
            self.generation
                .eos
                .as_ref()
                .map(|ids| ids.iter().copied().map(u32::from).collect()),
            self.generation.sampling,
        );
        let mut metadata: BTreeMap<String, Rc<str>> = [(
            TransformerCheckpointRecord::KEY.to_owned(),
            Rc::<str>::from(serde_json::to_string(&checkpoint)?),
        )]
        .into_iter()
        .collect();
        if let Some(images) = &self.image_input {
            metadata.insert(
                crate::image::IMAGE_METADATA_KEY.to_owned(),
                serde_json::to_string(images.assets())?.into(),
            );
        }
        Ok(metadata)
    }
}
