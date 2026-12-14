//! Transformer construction data inside the existing native state checkpoint.
//! Weights, aliases and codecs stay with NN; devices and lane policy are not saved.
use super::{
    AutoTransformerModel,
    EncodingFormat,
    EncodingOptions,
    EncodingPreset,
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
    ExportObserver,
    ExportOptions,
    ExportReport,
    QuantizedFormat,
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
    pub eos: Option<Vec<U24>>,
    pub sampling: Option<crate::SamplingHints>,
}

/// Decode construction metadata before selecting lanes or acquiring tensor payloads.
pub(crate) fn read(source: &SourceArchive<'_>) -> Result<(TransformerConfig, GenerationMetadata)> {
    let record = TransformerCheckpointRecord::read_native(source)?;
    let config = TransformerConfig::from_json(record.config)?;
    let generation_eos = record
        .generation_eos
        .map(|ids| {
            ids.into_iter()
                .map(|id| {
                    ensure!(
                        (id as usize) < config.vocab_size(),
                        "checkpoint EOS is outside the vocabulary"
                    );
                    U24::checked(id).context("checkpoint EOS exceeds U24 capacity")
                })
                .collect::<Result<Vec<_>>>()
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

impl AutoTransformerModel {
    /// Save updated projection masters in their deployment formats. A full
    /// file includes frozen weights and config; a trainable-only file is loaded
    /// through `ModelLoadOptions::qat_replacements` alongside its original GGUF.
    #[cfg(feature = "ggml")]
    pub async fn save_weight_qat(&self, path: impl AsRef<Path>, mode: clumsy_nn::QatExport) -> Result<ExportReport> {
        let metadata = if mode == clumsy_nn::QatExport::Full {
            self.checkpoint_metadata()?
        } else {
            BTreeMap::new()
        };
        self.placement.export_weight_qat(path.as_ref(), mode, &metadata).await
    }
    /// Save a full-parameter training load as a self-describing single-file
    /// native checkpoint: the trained state with the model's configuration, its
    /// effective EOS override and any loaded visual component with its processor
    /// assets. LoRA and QAT loads are refused because their state holds only
    /// the trained factors or projections; `export_merged` and `save_weight_qat`
    /// write those as standalone checkpoints.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "model.checkpoint.save_training"))]
    pub async fn save_training_state(&self, path: impl AsRef<Path>) -> Result<()> {
        let store = self.training.as_ref().context("model was not loaded for training")?;
        ensure!(
            !self.placement.trains_partial_state()?,
            "a LoRA or QAT training state holds only the trained factors or projections; \
             use export_merged or save_weight_qat"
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
        let mut model = Self::from_archive(config, source, device, options).await?;
        model.generation = generation;
        Ok(model)
    }
    /// Export immutable inference weights with their construction configuration
    /// and any EOS override and sampling hints. Uses bounded native sharded export, retaining
    /// aliases/codecs and any loaded visual component's processor assets, but no
    /// device placement, lane state, tokenizer or template. Text-only exports do
    /// not advertise a complete visual component or include undeclared towers.
    /// Reload the returned index, or its directory if it has no HF config.json.
    /// For ordinary full-model training, use [`Self::save_training_state`].
    /// For selective GGUF QAT, use `save_weight_qat` to write packed replacements
    /// for the original base or a standalone checkpoint with the frozen weights.
    /// Imported tensorwide HF FP8 is rejected because native state cannot retain
    /// its dynamic-row activation policy; use the placement's HF exporter instead.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "model.checkpoint.export"))]
    pub async fn export(&self, directory: impl AsRef<Path>, options: ExportOptions) -> Result<ExportReport> {
        self.placement
            .export_with_metadata(directory, options, &self.checkpoint_metadata()?)
            .await
    }
    /// Export a LoRA training load as an inference checkpoint with each adapter
    /// folded into its base weight, stored as the base was. Layout, metadata and reloading match `export`;
    /// the [placement exporter](clumsy_nn::Placement::export_merged_with_metadata)
    /// states the arithmetic and which targets it rejects. It succeeds however much of
    /// an update the stored rounding removes; `ExportReport::merged` measures it per
    /// weight. LoRA merge does not support a GGUF base; keep its adapter separate.
    pub async fn export_merged(&self, directory: impl AsRef<Path>, options: ExportOptions) -> Result<ExportReport> {
        self.placement
            .export_merged_with_metadata(directory, options, &self.checkpoint_metadata()?)
            .await
    }
    /// Export one portable chat-model file containing immutable weights, selected
    /// architecture/configuration, effective EOS and exact chat assets. Loaded
    /// visual weights and their processor assets use the same file. The path
    /// must not exist. No graph, runtime profile, lanes or training state is saved.
    /// Weight copying is bounded; host metadata is subject to the archive header
    /// limit. The loaded model's residency is unchanged by this operation.
    pub async fn export_bundle(
        &self,
        path: impl AsRef<Path>,
        assets: &ChatAssets,
        buffer_bytes: usize,
    ) -> Result<ExportReport> {
        self.placement
            .export_file_with_metadata(path, buffer_bytes, &self.bundle_metadata(assets)?)
            .await
    }
    /// Export a portable bundle with newly quantized BF16 projection matrices.
    /// Attention/MLP linears, including Qwen recurrent projections, are eligible.
    /// Embeddings, output heads, norms, biases, convolution and PLE stay unchanged;
    /// a protected alias also keeps its canonical weight unchanged.
    /// Source/resident weights are not mutated. Quantization uses per-tensor CPU
    /// input/output and scratch beyond `buffer_bytes`; quality is format-dependent.
    pub async fn export_bundle_quantized(
        &self,
        path: impl AsRef<Path>,
        assets: &ChatAssets,
        buffer_bytes: usize,
        quantization: QuantizedFormat,
    ) -> Result<ExportReport> {
        let encoding = EncodingOptions {
            format: EncodingFormat::from_format(quantization)?,
            preset: EncodingPreset::Uniform,
            layers: None,
            tier_formats: None,
        };
        self.export_bundle_with_encoding(path, assets, buffer_bytes, Some(&encoding), None)
            .await
    }
    /// Export a versioned projection recipe into the ordinary native bundle.
    /// Family policy owns logical roles/layer selection; NN owns alias safety,
    /// per-tensor encoders, observations and atomic publication. With no encoding
    /// policy, all source weights are copied unchanged with the same observations.
    pub async fn export_bundle_with_encoding(
        &self,
        path: impl AsRef<Path>,
        assets: &ChatAssets,
        buffer_bytes: usize,
        encoding: Option<&EncodingOptions>,
        observer: Option<&dyn ExportObserver>,
    ) -> Result<ExportReport> {
        let mut metadata = self.bundle_metadata(assets)?;
        match encoding {
            Some(options) => {
                let policy = self.config.projection_encoding(options)?;
                metadata.insert(
                    ProjectionEncoding::METADATA_KEY.into(),
                    serde_json::to_string(&policy.metadata())?.into(),
                );
                let select = |info: &clumsy_nn::StateInfo| policy.decision(info);
                self.placement
                    .export_file_with_policy(path, buffer_bytes, &metadata, Some(&select), observer)
                    .await
            }
            None => {
                self.placement
                    .export_file_with_policy(path, buffer_bytes, &metadata, None, observer)
                    .await
            }
        }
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
