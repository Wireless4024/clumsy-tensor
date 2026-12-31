//! Config selection happens once; concrete parsing and loading belong to models.
use super::{
    KvFormat,
    LoadedModel,
    ModelFuture,
    ModelLoadOptions,
};
use anyhow::{
    Context,
    bail,
    ensure,
};
use clumsy_nn::{
    Device,
    LoadMode,
    Result,
    SourceArchive,
};
use std::{
    any::Any,
    fmt::Debug,
    rc::Rc,
};

/// Qualified loading/execution surfaces, independent of architecture names.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ModelCapabilities {
    pub training: bool,
    /// Recompute decoder blocks during resident LoRA training.
    pub activation_checkpointing: bool,
    /// Native projection export using the registered decoder's layer geometry.
    pub projection_encoding: bool,
    pub resident_placement: bool,
    /// Default for an omitted text inference request, not a list of allowed codecs.
    pub default_kv_format: KvFormat,
    pub packed_weights: bool,
    pub streamed_weights: bool,
    pub generation: bool,
    pub pretrained: bool,
    /// Saved LoRA factors applied as frozen residuals on an inference load.
    pub inference_adapters: bool,
}
impl ModelCapabilities {
    pub(crate) const INFERENCE_ONLY: Self = Self {
        training: false,
        activation_checkpointing: false,
        projection_encoding: false,
        resident_placement: false,
        default_kv_format: KvFormat::Bf16,
        packed_weights: true,
        streamed_weights: false,
        generation: false,
        pretrained: true,
        inference_adapters: false,
    };
    /// Resolve Auto's load-mode default. Codec availability and parameters
    /// belong to paged history; device and allocation checks run on the actual cache.
    pub fn resolve_kv_format(self, request: Option<KvFormat>, mode: LoadMode) -> Result<KvFormat> {
        let format = request.unwrap_or(match mode {
            LoadMode::Inference => self.default_kv_format,
            LoadMode::Training => KvFormat::Bf16,
        });
        ensure!(
            mode != LoadMode::Training || format == KvFormat::Bf16,
            "encoded KV is not supported for Auto training: {format}"
        );
        format.validate()?;
        Ok(format)
    }
}
pub(crate) type ModelLoadFuture<'a> = ModelFuture<'a, LoadedModel>;
pub(crate) type AdapterFuture<'a> = ModelFuture<'a, (clumsy_nn::LoraConfig, clumsy_nn::LoraFactors)>;
pub(crate) trait ModelConfig: Debug {
    fn as_any(&self) -> &dyn Any;
    fn to_json(&self) -> Result<serde_json::Value>;
    fn checkpoint_json(&self, _images: bool) -> Result<serde_json::Value> {
        self.to_json()
    }
    fn image_asset_filename(&self) -> Option<&'static str> {
        None
    }
    fn supports_image_training(&self) -> bool {
        false
    }
    fn vocab_size(&self) -> usize;
    fn layer_count(&self) -> usize;
    fn max_seq_len(&self) -> usize;
    fn evaluation_bos(&self) -> Result<Option<clumsy_nn::U24>> {
        Ok(None)
    }
    /// Refuse what the family does not implement, reading the config alone.
    /// The family's constructor makes the same refusals first; a pretrained
    /// load calls this before it acquires weights. Parsing, editing and
    /// exporting a config do not call it.
    fn supports(&self) -> Result<()>;
    /// Bind a donor's prediction weights under the names this target consumes.
    fn adopt_mtp(
        &self,
        target: &mut SourceArchive<'_>,
        donor: SourceArchive<'static>,
        config: Option<serde_json::Value>,
    ) -> Result<()>;
    /// Read a saved adapter into the LoRA selection and factors of this model's
    /// projections. `weights` is the base source the load is about to use, for
    /// models whose scopes depend on it.
    ///
    /// An override decides where each PEFT module path lands. The file layout
    /// is not its to choose: [`crate::AdapterSource`] has already refused
    /// anything but plain Linear factors. The default takes each module path
    /// as the projection scope, which holds for a model that declares its
    /// projections under their HF module names. The load refuses whatever does
    /// not name one of its projections.
    fn read_adapter<'a>(
        &'a self,
        _weights: &'a SourceArchive<'_>,
        adapter: &'a crate::AdapterSource,
    ) -> AdapterFuture<'a> {
        Box::pin(adapter.file().read())
    }
    fn preview<'a>(
        &'a self,
        source: SourceArchive<'a>,
        device: Device,
        options: ModelLoadOptions,
        format: KvFormat,
    ) -> ModelFuture<'a, crate::ModelPreview>;
    fn load<'a>(
        &'a self,
        source: SourceArchive<'a>,
        device: Device,
        options: ModelLoadOptions,
        kv_format: KvFormat,
    ) -> ModelLoadFuture<'a>;
}
#[cfg(feature = "ggml")]
pub(crate) struct GgufRegistration {
    pub architecture: &'static str,
    pub config: fn(&clumsy_nn::GgufArchive<'_>) -> Result<TransformerConfig>,
    pub tokenizer: fn(&clumsy_nn::GgufArchive<'_>, usize) -> Result<tokenizers::Tokenizer>,
    /// Conventional generation stops in addition to the file's explicit IDs.
    pub extra_stops: &'static [&'static str],
}

/// Read a configuration from borrowed archive headers, without consuming
/// weights. Implementing this trait does not register a runtime model.
pub trait ArchiveConfig: Sized {
    fn from_archive(source: &SourceArchive<'_>) -> Result<Self>;

    #[cfg(feature = "ggml")]
    fn from_gguf_archive(_source: &clumsy_nn::GgufArchive<'_>) -> Result<Self> {
        Err(UnsupportedArchiveFormat {
            format: "GGUF",
            config: std::any::type_name::<Self>(),
        }
        .into())
    }
}

/// The requested config type has no importer for the selected archive format.
#[derive(Debug)]
pub struct UnsupportedArchiveFormat {
    pub format: &'static str,
    pub config: &'static str,
}
impl std::fmt::Display for UnsupportedArchiveFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} is not supported by {}", self.format, self.config)
    }
}
impl std::error::Error for UnsupportedArchiveFormat {}

#[cfg(feature = "ggml")]
pub(crate) fn gguf_config<C: ArchiveConfig + Into<TransformerConfig>>(
    archive: &clumsy_nn::GgufArchive<'_>,
) -> Result<TransformerConfig> {
    Ok(C::from_gguf_archive(archive)?.into())
}

pub(crate) struct Architecture {
    pub discovery: crate::catalog::Description,
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub model_type: &'static str,
    pub capabilities: ModelCapabilities,
    pub parse: fn(serde_json::Value) -> Result<TransformerConfig>,
    #[cfg(feature = "ggml")]
    pub gguf: Option<GgufRegistration>,
}
impl Architecture {
    pub(crate) fn read_config<C: ModelConfig>(
        &self,
        source: &SourceArchive<'_>,
        parse: fn(serde_json::Value) -> Result<C>,
    ) -> Result<C> {
        let json = source.deserialize_metadata(TransformerConfig::MODEL_CONFIG)?;
        let (found, name) = select(&json)?;
        ensure!(std::ptr::eq(self, found), "expected {}, found {name}", self.name);
        parse(json)
    }
    #[cfg(feature = "ggml")]
    pub(crate) fn check_gguf(&self, source: &clumsy_nn::GgufArchive<'_>) -> Result<()> {
        let expected = self
            .gguf
            .as_ref()
            .context("architecture has no GGUF importer")?
            .architecture;
        super::gguf::check_architecture(source, expected)
    }
}
// Families own their model registrations; no model-name dispatch in forward or serving.
const ARCHITECTURES: &[&[&Architecture]] = &[
    crate::smollm::ARCHITECTURES,
    crate::qwen::ARCHITECTURES,
    crate::gemma::ARCHITECTURES,
];

pub(crate) fn registered_architectures() -> impl Iterator<Item = &'static Architecture> {
    ARCHITECTURES.iter().flat_map(|family| family.iter().copied())
}

/// A concrete model-owned configuration selected by `architectures`. Legacy
/// configs without that list use `model_type`. Clones share local immutable
/// configuration; factories and loaded tensors have no Send/Sync requirement.
#[derive(Clone)]
pub struct TransformerConfig {
    hf_fp8: Option<clumsy_nn::HfFp8Config>,
    inner: Rc<dyn ModelConfig>,
    registration: &'static Architecture,
    architecture: &'static str,
}
impl Debug for TransformerConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TransformerConfig")
            .field("architecture", &self.architecture)
            .field("config", &self.inner)
            .finish()
    }
}
impl ArchiveConfig for TransformerConfig {
    fn from_archive(source: &SourceArchive<'_>) -> Result<Self> {
        Ok(source.deserialize_metadata(Self::MODEL_CONFIG)?)
    }
    /// Select the model-owned importer using the GGUF header, independent of its filename.
    #[cfg(feature = "ggml")]
    fn from_gguf_archive(archive: &clumsy_nn::GgufArchive<'_>) -> Result<Self> {
        let name = super::gguf::architecture(archive)?;
        let registration = registered_architectures()
            .filter_map(|registration| registration.gguf.as_ref())
            .find(|gguf| gguf.architecture == name)
            .with_context(|| format!("unsupported GGUF architecture: {name}"))?;
        (registration.config)(archive)
    }
}
impl TransformerConfig {
    #[cfg(feature = "ggml")]
    pub(crate) fn gguf(&self) -> Result<&GgufRegistration> {
        self.registration
            .gguf
            .as_ref()
            .context("architecture has no GGUF importer")
    }
    pub(crate) fn new(config: impl ModelConfig + 'static, registration: &'static Architecture) -> Self {
        Self {
            inner: Rc::new(config),
            hf_fp8: None,
            registration,
            architecture: registration.name,
        }
    }
    /// Select a registered architecture, then parse its full config into typed
    /// settings. Admission belongs to the model's constructor, not this parse.
    ///
    /// A non-null root `architectures` takes precedence over
    /// `text_config.architectures`. The first registered name in that list wins;
    /// an unsupported nonempty list is an error. An absent or empty selected list
    /// falls back to the effective text config's `model_type`. Thus an empty root
    /// list suppresses the nested list, while a missing or null root permits it.
    ///
    /// Concrete parsers receive the whole document so they can retain outer
    /// defaults such as tied embeddings. Registration selects an implementation,
    /// not qualification for every device or loading mode; inspect capabilities.
    pub fn from_json(json: serde_json::Value) -> Result<Self> {
        let (registration, architecture) = select(&json)?;
        let hf_fp8 = clumsy_nn::HfFp8Config::from_model_json(&json)?;
        // Pass the complete document: individual parsers own nested text config
        // and outer defaults such as Qwen's tied-embedding policy.
        let mut config = (registration.parse)(json)?;
        config.architecture = architecture;
        config.hf_fp8 = hf_fp8;
        Ok(config)
    }
    pub fn architecture(&self) -> &'static str {
        self.architecture
    }
    pub(crate) fn cache_identity(&self) -> Result<serde_json::Value> {
        Ok(
            serde_json::json!({"architecture":self.architecture, "config":self.inner.to_json()?,
            "hf_fp8":self.hf_fp8}),
        )
    }
    /// Native checkpoints describe interpreted weights, not an external HF
    /// quantization layout. Serialize the concrete geometry without import hints.
    pub(super) fn checkpoint_json(&self, images: bool) -> Result<serde_json::Value> {
        let mut json = self.inner.checkpoint_json(images)?;
        json["architectures"] = serde_json::json!([self.architecture]);
        Ok(json)
    }
    /// Application compatibility includes import policy as well as concrete
    /// model geometry. Checkpoint export intentionally omits those import hints.
    pub(crate) fn source_json(&self, images: bool) -> Result<serde_json::Value> {
        Ok(serde_json::json!({
            "config": self.checkpoint_json(images)?,
            "hf_fp8": self.hf_fp8,
        }))
    }
    pub(crate) fn adapt_source<'a>(&self, source: SourceArchive<'a>) -> Result<SourceArchive<'a>> {
        match &self.hf_fp8 {
            Some(config) => source.with_hf_fp8(config),
            None => Ok(source),
        }
    }
    pub fn model_type(&self) -> &'static str {
        self.registration.model_type
    }
    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    pub(super) fn projection_layer_count(&self) -> Result<usize> {
        ensure!(
            self.capabilities().projection_encoding,
            "no export encoding policy for {}",
            self.model_type()
        );
        Ok(self.inner.layer_count())
    }
    pub fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len()
    }
    /// Unscored BOS required for each independent teacher-forced text window.
    /// This does not modify tokenized/chat inputs or imply a training label.
    pub fn evaluation_bos(&self) -> Result<Option<clumsy_nn::U24>> {
        self.inner.evaluation_bos()
    }
    pub fn capabilities(&self) -> ModelCapabilities {
        self.registration.capabilities
    }
    /// Processor asset selected by the family when visual construction metadata
    /// is present. This does not allocate or qualify a loaded visual component.
    pub fn image_asset_filename(&self) -> Option<&'static str> {
        self.inner.image_asset_filename()
    }
    pub(super) fn supports_image_training(&self) -> bool {
        self.hf_fp8.is_none() && self.inner.supports_image_training()
    }
    /// Optional typed inspection; routing and execution never depend on downcasts.
    pub fn downcast_ref<C: Any>(&self) -> Option<&C> {
        self.inner.as_any().downcast_ref()
    }
    pub(crate) fn supports(&self) -> Result<()> {
        self.inner.supports()
    }
    pub(super) fn adopt_mtp(
        &self,
        target: &mut SourceArchive<'_>,
        donor: SourceArchive<'static>,
        config: Option<serde_json::Value>,
    ) -> Result<()> {
        self.inner.adopt_mtp(target, donor, config)
    }
    pub(super) fn read_adapter<'a>(
        &'a self,
        weights: &'a SourceArchive<'_>,
        adapter: &'a crate::AdapterSource,
    ) -> AdapterFuture<'a> {
        self.inner.read_adapter(weights, adapter)
    }
    pub(crate) fn preview<'a>(
        &'a self,
        source: SourceArchive<'a>,
        device: Device,
        options: ModelLoadOptions,
        format: KvFormat,
    ) -> ModelFuture<'a, crate::ModelPreview> {
        self.inner.preview(source, device, options, format)
    }
    pub(super) fn load<'a>(
        &'a self,
        source: SourceArchive<'a>,
        device: Device,
        options: ModelLoadOptions,
        kv_format: KvFormat,
    ) -> ModelLoadFuture<'a> {
        match options.tuning_profile.clone() {
            Some(profile) => Box::pin(async move {
                clumsy_nn::tuning::with_tuning_profile(&profile, || self.inner.load(source, device, options, kv_format))
                    .await
            }),
            None => self.inner.load(source, device, options, kv_format),
        }
    }
}
fn select(json: &serde_json::Value) -> Result<(&'static Architecture, &'static str)> {
    let text = json.get("text_config").unwrap_or(json);
    let names = json
        .get("architectures")
        .filter(|value| !value.is_null())
        .or_else(|| text.get("architectures").filter(|value| !value.is_null()));
    if let Some(names) = names {
        let names = names
            .as_array()
            .context("config architectures must be an array of strings")?
            .iter()
            .map(|name| name.as_str().context("config architectures must contain strings"))
            .collect::<Result<Vec<_>>>()?;
        if !names.is_empty() {
            for name in &names {
                for &registration in ARCHITECTURES.iter().flat_map(|family| family.iter()) {
                    if *name == registration.name {
                        return Ok((registration, registration.name));
                    }
                    if let Some(&alias) = registration.aliases.iter().find(|&&alias| alias == *name) {
                        return Ok((registration, alias));
                    }
                }
            }
            bail!("unsupported transformer architectures: {}", names.join(", "));
        }
    }
    let kind = text
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .context("model config needs architectures or model_type")?;
    ARCHITECTURES
        .iter()
        .flat_map(|family| family.iter())
        .find(|registration| registration.model_type == kind)
        .map(|&registration| (registration, registration.name))
        .with_context(|| format!("unsupported transformer model_type={kind}"))
}
