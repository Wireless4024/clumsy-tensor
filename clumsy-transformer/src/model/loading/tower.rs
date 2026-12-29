//! Optional vision tower attached to a text decoder's placement.
use crate::image::{
    ImageAssets,
    ImageBackend,
    ImageInput,
    ImageModel,
    ImageTokens,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Device,
    Placement,
    Result,
    SourceArchive,
};
use std::rc::Rc;

/// Retained visual metadata does not require loading or qualifying the tower.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct ImageModelConfig<V> {
    pub vision: V,
    pub start_token_id: Option<u32>,
    pub end_token_id: Option<u32>,
}

pub(crate) struct ImageRuntime<C, P, E> {
    pub config: C,
    pub processor: P,
    pub encoder: E,
}

/// Geometry and feature insertion differ by family; both processors plan and
/// prepare pixels for their own encoder without a device transfer in between.
macro_rules! image_backend {
    () => {
        impl $crate::image::ImageBackend for $crate::model::tower::ImageRuntime<Config, ImageProcessor, VisionEncoder> {
            fn max_context_tokens(&self) -> usize {
                self.config.decoder.max_position_embeddings
            }
            fn plan(&self, sizes: &[[usize; 2]]) -> Result<$crate::image::ImagePlan> {
                self.processor.plan(sizes)
            }
            async fn encode(&self, images: &[$crate::image::RgbImage], max_output_bytes: usize) -> Result<Vec<Tensor>> {
                self.encoder
                    .encode(
                        &self
                            .processor
                            .prepare(images, self.encoder.device(), max_output_bytes)
                            .await?,
                    )
                    .await
            }
            fn prepare(
                &self,
                tokens: Vec<U24>,
                features: Vec<ImageFeatures>,
                geometry: &[$crate::image::ImageGeometry],
            ) -> Result<PreparedPrompt> {
                self.config.prepare_features(tokens, features, geometry)
            }
        }
    };
}
pub(crate) use image_backend;

pub(crate) struct Tower<P, V> {
    processor: P,
    vision: V,
    tokens: ImageTokens,
    assets: ImageAssets,
}

impl<P, V> Tower<P, V> {
    pub(crate) fn prepare<T>(
        source: &SourceArchive<'_>,
        metadata: Option<&ImageModelConfig<T>>,
        options: &super::ModelLoadOptions,
        parse: impl FnOnce(serde_json::Value) -> Result<P>,
        validate: impl FnOnce(&ImageModelConfig<T>, &P) -> Result<(ImageTokens, V)>,
    ) -> Result<Option<Self>> {
        let Some(images) = &options.images else { return Ok(None) };
        ensure!(!source.is_gguf(), "image input requires a safetensors visual tower");
        let metadata = metadata.context("visual configuration is missing")?;
        let assets = images.assets.as_ref().context("image processor assets are missing")?;
        let processor = parse(serde_json::from_str(assets.processor_json())?)?;
        let (tokens, vision) = validate(metadata, &processor)?;
        // Only the wrappers always reach the token table. Gemma replaces
        // image placeholders with PAD; Qwen validates its own in-vocab ID.
        ensure!(
            [tokens.start, tokens.end]
                .iter()
                .all(|&id| (id as usize) < tokens.vocab_size),
            "image wrapper is outside the vocabulary"
        );
        Ok(Some(Self {
            processor,
            vision,
            tokens,
            assets: assets.clone(),
        }))
    }

    pub(crate) async fn bind<C: Clone, E>(
        setup: Option<Self>,
        config: &C,
        placement: &Placement,
        device: Device,
        declare: impl AsyncFnOnce(V, Placement, Device) -> Result<E>,
    ) -> Result<Option<Rc<dyn ImageInput>>>
    where
        ImageRuntime<C, P, E>: ImageBackend + 'static,
    {
        let Some(Self {
            processor,
            vision,
            tokens,
            assets,
        }) = setup
        else {
            return Ok(None);
        };
        let encoder = declare(vision, placement.clone(), device).await?;
        Ok(Some(ImageModel::bind(
            ImageRuntime {
                config: config.clone(),
                processor,
                encoder,
            },
            tokens,
            assets,
        )?))
    }
}
