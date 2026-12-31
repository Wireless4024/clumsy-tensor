//! Typed and registry loads share declaration, admission and replay selection.
//! Only the registry erases the concrete model and allocates a lane runtime.
use super::{
    ModelLoadOptions,
    ResidentLoading,
    StreamingLoad,
};
use crate::decoder::{
    KvFormat,
    StateSpec,
    TokenModel,
};
use crate::image::ImageInput;
use crate::model::{
    LoadedModel,
    ModelLoadFuture,
    TransformerModel,
};
use clumsy_nn::{
    Device,
    LoadMode,
    Placement,
    PlacementProfile,
    Result,
    SourceArchive,
    VarStore,
};
use std::borrow::Cow;
use std::rc::Rc;

/// GGUF can expose both prefixes for one tensor. Only native state aliases
/// carry evidence of a wrapped language tower beyond the physical names.
pub(crate) fn decoder_scope(source: &SourceArchive<'_>) -> Result<&'static str> {
    let state = if source.uses_gguf_layout()? {
        None
    } else {
        crate::vision::stored_state(source)?
    };
    Ok(decoder_prefix(source.tensors(), state.as_deref()))
}

pub(crate) fn decoder_prefix<T>(
    tensors: &std::collections::BTreeMap<Rc<str>, T>,
    state: Option<&clumsy_nn::SavedState>,
) -> &'static str {
    const EMBEDDING: &str = "model.language_model.embed_tokens.weight";
    if tensors.contains_key(EMBEDDING) || state.is_some_and(|state| state.aliases.contains_key(EMBEDDING)) {
        "model.language_model"
    } else {
        "model"
    }
}

pub(crate) struct TextLoad<'a> {
    pub options: &'a ModelLoadOptions,
    pub profile: Option<Cow<'a, PlacementProfile>>,
    pub weight_budget: u64,
    pub format: KvFormat,
}

pub(crate) struct Declared<M> {
    pub model: M,
    pub placement: Placement,
    pub image_input: Option<Rc<dyn ImageInput>>,
}

pub(crate) trait TextModel: Sized {
    type Config;
    /// Handles whose values are only available after materialization.
    type Deferred;
    async fn declare_text(
        config: Self::Config,
        source: SourceArchive<'_>,
        device: Device,
        load: &TextLoad<'_>,
    ) -> Result<(Declared<Self>, Self::Deferred)>;
    fn state(&self) -> Result<StateSpec>;
    async fn finish(&mut self, _: Self::Deferred) -> Result<()> {
        Ok(())
    }
    async fn select_replay(&mut self, placement: &Placement) -> Result<()>;
    async fn stream(&mut self, _: StreamingLoad<'_>) -> Result<()> {
        anyhow::bail!("this decoder does not support streamed weights")
    }
}

impl TextLoad<'_> {
    async fn load<M: TextModel>(
        self,
        config: M::Config,
        source: SourceArchive<'_>,
        device: Device,
        transfer: clumsy_nn::LoadOptions,
    ) -> Result<(Declared<M>, Option<VarStore>)> {
        let loading = ResidentLoading::new(&source, &device, self.options);
        let (mut declared, deferred) = M::declare_text(config, source, device.clone(), &self).await?;
        let model = &mut declared.model;
        let placement = &declared.placement;
        let training = if self.options.weight_streaming.is_some() {
            model
                .stream(StreamingLoad {
                    placement,
                    execution: &device,
                    profile: self.profile.expect("streaming placement").into_owned(),
                    options: self.options,
                    transfer,
                })
                .await?;
            None
        } else {
            loading
                .materialize(placement, self.profile.as_deref(), || model.state())
                .await?
        };
        model.finish(deferred).await?;
        if self.options.mode == LoadMode::Inference && self.options.weight_streaming.is_none() {
            model.select_replay(placement).await?;
        }
        Ok((declared, training))
    }

    pub(crate) async fn direct<M: TextModel>(
        config: M::Config,
        source: SourceArchive<'_>,
        device: Device,
        format: KvFormat,
        weight_budget: u64,
        profile: Option<&PlacementProfile>,
    ) -> Result<M> {
        let request = TextLoad {
            options: &ModelLoadOptions::default(),
            profile: profile.map(Cow::Borrowed),
            weight_budget,
            format,
        };
        let (loaded, _) = request.load::<M>(config, source, device, Default::default()).await?;
        Ok(loaded.model)
    }

    pub(crate) async fn rolling<M: TextModel>(
        config: M::Config,
        source: SourceArchive<'_>,
        device: Device,
        format: KvFormat,
        policy: crate::WeightStreaming,
        transfer: clumsy_nn::LoadOptions,
    ) -> Result<M> {
        policy.source.validate()?;
        let request = TextLoad {
            options: &ModelLoadOptions {
                weight_streaming: Some(policy),
                ..Default::default()
            },
            profile: Some(Cow::Owned(PlacementProfile::default())),
            weight_budget: policy.budget_bytes,
            format,
        };
        let (loaded, _) = request.load::<M>(config, source, device, transfer).await?;
        Ok(loaded.model)
    }

    fn registered(options: &ModelLoadOptions, format: KvFormat) -> Result<TextLoad<'_>> {
        Ok(TextLoad {
            options,
            profile: Some(Cow::Owned(options.resolved_placement()?)),
            weight_budget: options.weight_streaming.map_or(u64::MAX, |s| s.budget_bytes),
            format,
        })
    }

    pub(crate) async fn preview<M: TextModel + TokenModel>(
        config: M::Config,
        source: SourceArchive<'_>,
        device: Device,
        options: ModelLoadOptions,
        format: KvFormat,
        layer_count: usize,
        tied_embeddings: bool,
    ) -> Result<crate::ModelPreview> {
        let request = Self::registered(&options, format)?;
        let loading = ResidentLoading::new(&source, &device, &options);
        let (declared, _) = M::declare_text(config, source, device, &request).await?;
        let (placement, memory_admission) = if options.weight_streaming.is_none() {
            let profile = request.profile.as_deref().expect("registered placement");
            let (report, _loader) = loading.resolve(&declared.placement, profile)?;
            let admission = match super::preflight(&declared.placement, &loading.execution, &loading.options, || {
                declared.model.state()
            }) {
                Ok(_) => options
                    .progress
                    .as_ref()
                    .and_then(|progress| progress.snapshot().memory_admission),
                Err(error) => Some(error.downcast::<clumsy_nn::resource::Denied>()?.report),
            };
            (Some(report), admission)
        } else {
            (None, None)
        };
        Ok(crate::ModelPreview {
            draft: declared.model.draft_head(),
            layer_count,
            tied_embeddings,
            placement,
            memory_admission,
        })
    }

    pub(crate) fn auto<'a, M: TextModel + TokenModel + TransformerModel + 'static>(
        config: M::Config,
        source: SourceArchive<'a>,
        device: Device,
        options: ModelLoadOptions,
        format: KvFormat,
    ) -> ModelLoadFuture<'a>
    where
        M::Config: 'a,
    {
        Box::pin(async move {
            let request = Self::registered(&options, format)?;
            let (loaded, training) = request.load::<M>(config, source, device, Default::default()).await?;
            LoadedModel::new(loaded.model, loaded.placement, training, loaded.image_input, &options).await
        })
    }
}

// Both typed and automatic loads use the family's registration. Only the GGUF
// geometry reader differs; call it after checking the archive's architecture.
macro_rules! archive_config {
    ($gguf:path) => {
        impl From<Config> for TransformerConfig {
            fn from(config: Config) -> Self {
                Self::new(config, &ARCHITECTURE)
            }
        }
        impl $crate::ArchiveConfig for Config {
            fn from_archive(source: &SourceArchive<'_>) -> Result<Self> {
                ARCHITECTURE.read_config(source, Self::from_json)
            }
            #[cfg(feature = "ggml")]
            fn from_gguf_archive(source: &clumsy_nn::GgufArchive<'_>) -> Result<Self> {
                ARCHITECTURE.check_gguf(source)?;
                $gguf(source)
            }
        }
    };
}
pub(crate) use archive_config;

macro_rules! text_config {
    ($model:ty $(, $processor:literal)?) => {
        fn as_any(&self) -> &dyn std::any::Any { self }
        fn to_json(&self) -> Result<serde_json::Value> { Ok(serde_json::to_value(self)?) }
        fn vocab_size(&self) -> usize { self.embedding.vocab_size }
        fn max_seq_len(&self) -> usize { self.decoder.max_position_embeddings }
        fn supports(&self) -> Result<()> { supports(self) }
        $(
            fn checkpoint_json(&self, images: bool) -> Result<serde_json::Value> {
                if images { return self.to_json(); }
                let mut config = self.clone();
                config.decoder.image_model = None;
                config.to_json()
            }
            fn image_asset_filename(&self) -> Option<&'static str> {
                self.decoder.image_model.as_ref().map(|_| $processor)
            }
            fn supports_image_training(&self) -> bool { self.decoder.image_model.is_some() }
        )?
        fn preview<'a>(&'a self, source: SourceArchive<'a>, device: Device, options: ModelLoadOptions, format: KvFormat) -> $crate::model::ModelFuture<'a, $crate::ModelPreview> {
            Box::pin($crate::model::text::TextLoad::preview::<$model>(
                self.clone(), source, device, options, format, self.layer_count(), self.decoder.tie_word_embeddings,
            ))
        }
        fn load<'a>(&'a self, source: SourceArchive<'a>, device: Device, options: ModelLoadOptions, format: KvFormat) -> $crate::model::ModelLoadFuture<'a> {
            $crate::model::text::TextLoad::auto::<$model>(self.clone(), source, device, options, format)
        }
    }
}
pub(crate) use text_config;

macro_rules! placed_loader {
    () => {
        pub fn load(path: impl AsRef<Path>, device: Device) -> impl Future<Output = Result<Self>> {
            Self::load_with_placement(path, device, u64::MAX, None)
        }
        /// Weight budgets exclude activations and KV. The profile selects
        /// residency and how much host backing to retain between group uses.
        pub async fn load_with_placement(
            path: impl AsRef<Path>,
            device: Device,
            weight_budget: u64,
            profile: Option<&PlacementProfile>,
        ) -> Result<Self> {
            let (config, weights) = $crate::open_archive::<Config>(path).await?;
            Self::from_archive(config, weights, device, weight_budget, profile).await
        }
        pub fn from_archive(
            config: Config,
            source: SourceArchive<'_>,
            device: Device,
            weight_budget: u64,
            profile: Option<&PlacementProfile>,
        ) -> impl Future<Output = Result<Self>> {
            $crate::model::text::TextLoad::direct::<Self>(
                config,
                source,
                device,
                ARCHITECTURE.capabilities.default_kv_format,
                weight_budget,
                profile,
            )
        }
    };
}
pub(crate) use placed_loader;
