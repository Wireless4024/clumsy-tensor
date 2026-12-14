//! Resident Qwen3.5 still-image tower and language-width patch merger.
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
// Changes: checked resident weight groups, native shared operations, per-image
// full attention and explicit projected-feature outputs; a private shared
// DeepStack path serves Qwen3-VL while Qwen3.5 remains final-projection-only.
use super::image::{
    ImageProcessor,
    PreparedImages,
};
use crate::qwen::vision::{
    Geometry,
    Tower,
};
use anyhow::ensure;
use clumsy_nn::{
    Device,
    Placement,
    PlacementOwner,
    Result,
    SourceArchive,
    Tensor,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::path::Path;

/// Dense Qwen3.5 vision configuration. Read the composite checkpoint JSON with
/// [`Self::from_json`]; the paired loader matches the projector to its text tower.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct VisionConfig {
    pub model_type: Box<str>,
    #[serde(flatten)]
    pub tower: Geometry,
}
impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            model_type: "qwen3_5_vision".into(),
            tower: Geometry::default(),
        }
    }
}
impl VisionConfig {
    pub fn from_json(json: serde_json::Value) -> Result<Self> {
        ensure!(
            json.get("model_type").and_then(|v| v.as_str()) == Some("qwen3_5"),
            "expected composite Qwen3.5 configuration"
        );
        Self::metadata(&json)
    }
    pub(crate) fn metadata(json: &serde_json::Value) -> Result<Self> {
        let (model_type, tower) = Geometry::metadata(json, "qwen3_5_vision", &[])?;
        Ok(Self { model_type, tower })
    }
    fn supports(&self) -> Result<()> {
        ensure!(
            self.tower.deepstack_visual_indexes.is_empty(),
            "Qwen3.5 deepstack visual features are unsupported"
        );
        ensure!(
            matches!(self.model_type.as_ref(), "qwen3_5" | "qwen3_5_vision"),
            "unsupported Qwen3.5 vision model type"
        );
        self.tower.supports()
    }
    /// Resize/normalization budgets may be customized; architecture geometry
    /// must continue to match the checkpoint's patch and merger weights.
    pub fn validate_processor(&self, processor: &ImageProcessor) -> Result<()> {
        self.tower.validate_processor(processor)
    }
}
/// Resident dense-BF16 visual component. Standalone loading owns its placement;
/// ordinary image loading shares the decoder placement so native export retains
/// every declared component. Text-only loading omits these weights. Outputs are
/// ready for [`crate::ImageFeatures`]; the loaded image-input adapter owns chat
/// spans and processor integration. Standalone loading is inference-only; paired
/// resident dense BF16 loading supports still-image training. Video is unsupported.
/// Persistent weight preflight excludes transient activations.
pub struct VisionEncoder {
    config: VisionConfig,
    tower: Tower,
}
impl VisionEncoder {
    pub async fn load(directory: impl AsRef<Path>, device: Device) -> Result<Self> {
        let directory = directory.as_ref();
        let (config, weights) = crate::pretrained::open_sidecar_directory(directory, |json| {
            let config = VisionConfig::from_json(json)?;
            config.validate_processor(&ImageProcessor::load(directory)?)?;
            Ok(config)
        })
        .await?;
        Self::from_archive(config, weights, device, u64::MAX).await
    }
    pub async fn from_archive(
        config: VisionConfig,
        source: SourceArchive<'_>,
        device: Device,
        weight_budget: u64,
    ) -> Result<Self> {
        ensure!(!source.is_gguf(), "Qwen vision requires safetensors weights");
        let options = crate::model::ModelLoadOptions::default();
        let loading = crate::model::ResidentLoading::new(&source, &device, &options);
        let placement = Placement::from_archive(
            source.into_owned(),
            vec![PlacementOwner::new("vision", device.clone(), weight_budget)],
        )?;
        let model = Self::declare(config, placement.clone(), device).await?;
        loading
            .materialize(&placement, None, || Ok(crate::decoder::StateSpec::default()))
            .await?;
        Ok(model)
    }
    pub(super) async fn declare(config: VisionConfig, placement: Placement, device: Device) -> Result<Self> {
        config.supports()?;
        let tower = Tower::declare(&config.tower, placement, device).await?;
        Ok(Self { config, tower })
    }
    pub fn config(&self) -> &VisionConfig {
        &self.config
    }
    pub fn device(&self) -> &Device {
        self.tower.device()
    }
    pub fn placement(&self) -> &Placement {
        self.tower.placement()
    }
    pub async fn encode(&self, images: &PreparedImages) -> Result<Vec<Tensor>> {
        self.encode_observed(images, |_, _| {}).await
    }
    /// Observe named intermediate tensors without transferring them to the host.
    /// Retaining observer handles retains their memory; ordinary encode drops
    /// intermediates as soon as the next stage no longer needs them.
    pub async fn encode_observed(
        &self,
        images: &PreparedImages,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<Vec<Tensor>> {
        Ok(self
            .tower
            .encode_features_observed(&self.config.tower, images, &mut observe)
            .await?
            .into_iter()
            .map(|output| output.hidden_states)
            .collect())
    }
}
