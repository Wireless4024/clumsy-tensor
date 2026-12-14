//! Ordered Qwen3-VL image features and early-layer DeepStack projections.
// Adapted from Hugging Face Transformers 5.20.1; see THIRD_PARTY_NOTICES.md.
// Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: shared native Qwen vision tower, independently admitted BF16 visual
// weights and independently owned per-image projections for text conditioning.
use super::LoadOptions;
use crate::qwen::vision::{
    Geometry,
    Tower,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Placement,
    PlacementOwner,
    Result,
    SourceArchive,
    Tensor,
    U24,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::path::Path;

pub use crate::qwen::qwen3_5::image::{
    ImageProcessor,
    PreparedImages,
};

/// `Qwen3VLVisionConfig.deepstack_visual_indexes` when a checkpoint omits it.
const DEFAULT_DEEPSTACK: [usize; 3] = [8, 16, 24];

/// Qwen3-VL vision geometry and the placeholder ID from its composite config.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct VisionConfig {
    pub model_type: Box<str>,
    #[serde(flatten)]
    pub tower: Geometry,
    pub image_token_id: u32,
}
impl VisionConfig {
    pub fn from_json(json: serde_json::Value) -> Result<Self> {
        ensure!(json["model_type"] == "qwen3_vl", "expected a dense Qwen3-VL wrapper");
        let (model_type, tower) = Geometry::metadata(&json, "qwen3_vl_vision", &DEFAULT_DEEPSTACK)?;
        let image_token_id = u32::try_from(
            json["image_token_id"]
                .as_u64()
                .context("missing Qwen3-VL image_token_id")?,
        )?;
        Ok(Self {
            model_type,
            tower,
            image_token_id,
        })
    }
    pub(in crate::qwen) fn supports(&self) -> Result<()> {
        ensure!(
            matches!(self.model_type.as_ref(), "qwen3_vl" | "qwen3_vl_vision"),
            "unsupported Qwen3-VL vision model type"
        );
        self.tower.supports()
    }
    pub fn validate_processor(&self, processor: &ImageProcessor) -> Result<()> {
        self.tower.validate_processor(processor)
    }
}

/// Owned BF16 visual rows before text fusion. All projections have shape
/// `[grid_h * grid_w / merge_size², text_hidden_size]` on one device.
/// Supply features produced by the same checkpoint as the text encoder.
#[derive(Clone, Debug)]
pub struct VisualFeatures {
    hidden_states: Tensor,
    deepstack: Vec<Tensor>,
    grid_thw: [usize; 3],
    spatial_merge_size: usize,
    image_token_id: u32,
}
impl VisualFeatures {
    /// Validate already projected main and DeepStack features without copying
    /// their backing. Their order is the config's ascending visual layer order.
    pub fn new(
        config: &VisionConfig,
        hidden_states: Tensor,
        deepstack: Vec<Tensor>,
        grid_thw: [usize; 3],
    ) -> Result<Self> {
        ensure!(
            config.image_token_id <= U24::MAX,
            "Qwen3-VL image token exceeds U24 capacity"
        );
        let [time, height, width] = grid_thw;
        let merge = config.tower.merger.spatial_merge_size;
        ensure!(
            time == 1
                && height > 0
                && width > 0
                && merge > 0
                && height.is_multiple_of(merge)
                && width.is_multiple_of(merge),
            "Qwen3-VL still-image grid must be [1, H, W] with positive divisible dimensions"
        );
        let rows = crate::image::product(&[height / merge, width / merge])?;
        ensure!(
            deepstack.len() == config.tower.deepstack_visual_indexes.len(),
            "Qwen3-VL DeepStack feature count differs from its configuration"
        );
        let device = hidden_states.device().to_owned();
        for value in std::iter::once(&hidden_states).chain(&deepstack) {
            crate::vision::dense_tensor(
                value,
                DType::BF16,
                &[rows, config.tower.merger.out_hidden_size],
                &device,
            )?;
        }
        Ok(Self {
            hidden_states,
            deepstack,
            grid_thw,
            spatial_merge_size: merge,
            image_token_id: config.image_token_id,
        })
    }
    pub fn hidden_states(&self) -> &Tensor {
        &self.hidden_states
    }
    pub fn deepstack(&self) -> &[Tensor] {
        &self.deepstack
    }
    pub fn grid_thw(&self) -> [usize; 3] {
        self.grid_thw
    }
    pub fn spatial_merge_size(&self) -> usize {
        self.spatial_merge_size
    }
    pub fn image_token_id(&self) -> u32 {
        self.image_token_id
    }
}

/// Independently resident visual weights. This owner declares only
/// `model.visual.*`; unrelated language weights in the source are never loaded.
/// One image produces the main projection and all configured DeepStack outputs.
pub struct VisionEncoder {
    config: VisionConfig,
    inner: Tower,
    training: Option<clumsy_nn::VarStore>,
}
impl VisionEncoder {
    pub async fn load(directory: impl AsRef<Path>, device: Device, options: LoadOptions) -> Result<Self> {
        Self::load_mode(directory.as_ref(), device, options, Default::default()).await
    }
    /// Train the dense BF16 tower (`None`) or only the selected visual Linear
    /// adapters (`Some`), retaining the main and DeepStack outputs.
    pub async fn load_for_training(
        directory: impl AsRef<Path>,
        device: Device,
        lora: Option<clumsy_nn::LoraConfig>,
    ) -> Result<Self> {
        Self::load_mode(
            directory.as_ref(),
            device,
            LoadOptions::default(),
            super::training_policy(lora),
        )
        .await
    }
    async fn load_mode(
        directory: &Path,
        device: Device,
        options: LoadOptions,
        policy: crate::ModelLoadOptions,
    ) -> Result<Self> {
        let (config, weights) = crate::pretrained::open_sidecar_directory(directory, VisionConfig::from_json).await?;
        Self::from_archive_admitted(config, weights, device, options, policy, |_| Ok(())).await
    }
    pub async fn from_archive(
        config: VisionConfig,
        source: SourceArchive<'_>,
        device: Device,
        options: LoadOptions,
    ) -> Result<Self> {
        Self::from_archive_admitted(config, source, device, options, Default::default(), |_| Ok(())).await
    }
    pub(crate) async fn from_archive_admitted(
        config: VisionConfig,
        source: SourceArchive<'_>,
        device: Device,
        options: LoadOptions,
        policy: crate::ModelLoadOptions,
        admit: impl FnOnce(&Placement) -> Result<()>,
    ) -> Result<Self> {
        if let Some(progress) = &options.progress {
            progress.clear_memory();
        }
        config.supports()?;
        options.phase_memory.validate()?;
        ensure!(
            !source.is_gguf(),
            "Qwen3-VL vision requires dense BF16 safetensors weights"
        );
        let inventory = super::dense_inventory(&source)?;
        let weight_budget = options.weight_budget;
        let policy = options.resident_policy(policy);
        let loading = crate::model::ResidentLoading::new(&source, &device, &policy);
        let placement = Placement::from_archive(
            source.into_owned(),
            vec![PlacementOwner::new("vision", device.clone(), weight_budget)],
        )?;
        if let Some(config) = &policy.lora {
            placement.configure_lora(config)?;
        }
        let inner = Tower::declare(&config.tower, placement.clone(), device).await?;
        super::require_dense_weights(&placement, &inventory)?;
        let training = loading
            .materialize_admitted(&placement, None, || Ok(crate::decoder::StateSpec::default()), admit)
            .await?;
        if let Some(progress) = &policy.progress {
            progress.stage("ready");
        }
        Ok(Self {
            config,
            inner,
            training,
        })
    }
    pub fn parameters(&self) -> Result<clumsy_nn::Parameters> {
        Ok(self
            .training
            .as_ref()
            .context("Qwen3-VL vision encoder was not loaded for training")?
            .parameters())
    }
    pub fn config(&self) -> &VisionConfig {
        &self.config
    }
    pub fn device(&self) -> &Device {
        self.inner.device()
    }
    pub fn placement(&self) -> &Placement {
        self.inner.placement()
    }
    pub async fn encode(&self, images: &PreparedImages) -> Result<VisualFeatures> {
        self.encode_observed(images, |_, _| {}).await
    }
    pub async fn encode_observed(
        &self,
        images: &PreparedImages,
        observe: impl FnMut(&str, &Tensor),
    ) -> Result<VisualFeatures> {
        ensure!(
            images.plan.images.len() == 1,
            "Qwen3-VL conditioning requires exactly one reference image"
        );
        self.encode_images_observed(images, observe)
            .await?
            .pop()
            .context("missing Qwen3-VL visual output")
    }
    /// Encode a nonempty ordered image batch. The shared tower executes each
    /// image independently and preserves its main and DeepStack projections.
    pub async fn encode_images(&self, images: &PreparedImages) -> Result<Vec<VisualFeatures>> {
        self.encode_images_observed(images, |_, _| {}).await
    }
    /// Observer names retain the shared tower's `image.{index}.` prefix.
    pub async fn encode_images_observed(
        &self,
        images: &PreparedImages,
        observe: impl FnMut(&str, &Tensor),
    ) -> Result<Vec<VisualFeatures>> {
        ensure!(
            !images.plan.images.is_empty(),
            "Qwen3-VL conditioning requires reference images"
        );
        self.inner
            .encode_features_observed(&self.config.tower, images, observe)
            .await?
            .into_iter()
            .map(|output| VisualFeatures::new(&self.config, output.hidden_states, output.deepstack, output.grid_thw))
            .collect()
    }
}
