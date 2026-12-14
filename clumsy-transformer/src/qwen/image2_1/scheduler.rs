//! Original Image 2.1 schedule policy and a single-request denoising loop.
// Resolution shift and model-time conversion adapted from Hugging Face Diffusers
// d9586a3dc62cce5091bdb7cff981d725f4a6dfe5, pipelines/qwenimage21/pipeline_qwenimage21.py.
// Copyright 2026 Qwen-Image Team, The HuggingFace Team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: validated original-profile configuration, explicit BF16 boundary,
// request-owned Euler state and optional prefix cache, borrowed DiT/conditioning,
// and no implicit CFG or VAE.
use super::dit::{
    PrefixCache,
    ReferenceImage,
    ReferenceShape,
    Transformer,
};
use crate::denoising::{
    EulerState,
    FlowMatchEuler,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    BF16,
    Result,
    Tensor,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::path::Path;

/// Original checkpoint scheduler settings. Generic Diffusers alternatives are
/// rejected explicitly. Base checkpoints shift and stretch a uniform grid;
/// distilled checkpoints supply the finished samples in their pipeline index.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Config {
    #[serde(rename = "_class_name")]
    pub class_name: String,
    pub num_train_timesteps: u32,
    pub base_image_seq_len: usize,
    pub max_image_seq_len: usize,
    pub base_shift: f64,
    pub max_shift: f64,
    pub shift: f64,
    pub shift_terminal: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_sigmas: Option<Box<[f32]>>,
    pub use_dynamic_shifting: bool,
    pub time_shift_type: String,
    #[serde(default)]
    pub invert_sigmas: bool,
    #[serde(default)]
    pub stochastic_sampling: bool,
    #[serde(default)]
    pub use_karras_sigmas: bool,
    #[serde(default)]
    pub use_exponential_sigmas: bool,
    #[serde(default)]
    pub use_beta_sigmas: bool,
}
impl Config {
    pub fn from_json(json: serde_json::Value) -> Result<Self> {
        Ok(serde_json::from_value(json)?)
    }
    /// Load scheduler_config.json from the supplied scheduler directory.
    pub fn load(directory: impl AsRef<Path>) -> Result<Self> {
        let directory = directory.as_ref();
        let mut config = Self::from_json(serde_json::from_slice(
            &std::fs::read(directory.join("scheduler_config.json")).context("reading Image 2.1 scheduler config")?,
        )?)?;
        if !config.use_dynamic_shifting {
            #[derive(Deserialize)]
            struct Index {
                sample_sigmas: Box<[f32]>,
            }
            let index = directory.join("../model_index.json");
            let index: Index =
                serde_json::from_slice(&std::fs::read(index).context("reading fixed-schedule pipeline index")?)?;
            config.sample_sigmas = Some(index.sample_sigmas);
        }
        Ok(config)
    }
    pub(super) fn supports(&self) -> Result<()> {
        ensure!(
            self.class_name == "FlowMatchEulerDiscreteScheduler",
            "expected FlowMatchEulerDiscreteScheduler"
        );
        ensure!(
            self.num_train_timesteps == 1000,
            "Image 2.1 uses the 1000-step training time scale"
        );
        match &self.sample_sigmas {
            Some(samples) => {
                ensure!(
                    !self.use_dynamic_shifting && self.shift == 1. && self.shift_terminal.is_none(),
                    "checkpoint sigmas require unit static shift and no terminal stretching"
                );
                FlowMatchEuler::from_samples(samples.to_vec(), self.num_train_timesteps)?;
            }
            None => ensure!(
                self.use_dynamic_shifting && self.time_shift_type == "exponential" && self.shift_terminal.is_some(),
                "expected dynamic exponential shifting or checkpoint sigmas"
            ),
        }
        ensure!(
            !self.invert_sigmas
                && !self.stochastic_sampling
                && !self.use_karras_sigmas
                && !self.use_exponential_sigmas
                && !self.use_beta_sigmas,
            "unsupported Image 2.1 scheduler mode"
        );
        Ok(())
    }
    /// Calculate the shift from the target latent grid, excluding text tokens.
    /// The maximum sequence-length setting is an interpolation anchor, not a cap.
    pub fn shift_for_grid(&self, height: usize, width: usize) -> Result<f64> {
        self.supports()?;
        ensure!(
            self.base_image_seq_len > 0 && self.max_image_seq_len > self.base_image_seq_len,
            "invalid Image 2.1 shift anchors"
        );
        ensure!(
            [height, width]
                .iter()
                .all(|&v| v > 0 && v <= 2048 && v.is_multiple_of(2)),
            "Image 2.1 latent sides must be positive even values at most 2048"
        );
        let tokens = height.checked_mul(width).context("Image 2.1 latent extent overflow")?;
        let slope = (self.max_shift - self.base_shift) / (self.max_image_seq_len - self.base_image_seq_len) as f64;
        let intercept = self.base_shift - slope * self.base_image_seq_len as f64;
        let mu = tokens as f64 * slope + intercept;
        ensure!(mu.is_finite(), "Image 2.1 resolution shift overflow");
        Ok(mu)
    }
    /// A distilled checkpoint has one trajectory, independent of resolution.
    pub fn schedule(&self, height: usize, width: usize, steps: usize) -> Result<FlowMatchEuler> {
        if let Some(samples) = &self.sample_sigmas {
            self.supports()?;
            ensure!(
                steps == samples.len(),
                "this checkpoint requires {} steps",
                samples.len()
            );
            ensure!(
                [height, width]
                    .iter()
                    .all(|&v| v > 0 && v <= 2048 && v.is_multiple_of(2)),
                "invalid latent grid"
            );
            return FlowMatchEuler::from_samples(samples.to_vec(), self.num_train_timesteps);
        }
        FlowMatchEuler::new(
            steps,
            self.shift_for_grid(height, width)?,
            self.shift_terminal.context("missing terminal stretch")?,
            self.num_train_timesteps,
        )
    }
}

/// Convert a raw scheduler time to the pipeline's BF16 normalized DiT input.
/// Raw time is rounded before division, and the quotient is rounded again.
pub fn model_timestep(raw_timestep: f32) -> Result<f32> {
    ensure!(
        raw_timestep.is_finite() && (0. ..=1000.).contains(&raw_timestep),
        "Image 2.1 raw timestep must be in [0,1000]"
    );
    Ok(BF16::from_f32(BF16::from_f32(raw_timestep).to_f32() / 1000.).to_f32())
}

/// One no-CFG request. Model weights, conditioning and ordered reference latents
/// are borrowed and cannot be substituted halfway through the request. The
/// latent/cursor pair is owned by this session. Prefix reuse is explicit; random
/// initialization and VAE decoding are separate. Cached requests snapshot
/// conditioning and references on the first successful advance; uncached
/// requests read the borrowed tensors each time.
pub struct DenoisingSession<'a> {
    transformer: &'a Transformer,
    conditioning: &'a Tensor,
    references: Vec<ReferenceImage<'a>>,
    state: EulerState,
    prefix: Option<PrefixCache<'a>>,
    max_cache_bytes: Option<usize>,
}
impl<'a> DenoisingSession<'a> {
    pub fn new(
        transformer: &'a Transformer,
        conditioning: &'a Tensor,
        initial_latents: Tensor,
        config: &Config,
        steps: usize,
    ) -> Result<Self> {
        Self::new_with_references(transformer, conditioning, &[], initial_latents, config, steps)
    }
    /// Start one ordered-reference request, cloning only borrowed descriptors.
    /// Each reference is already normalized in the VAE latent domain and its
    /// slots address the complete system-trimmed VLM conditioning. Empty
    /// references are ordinary generation; the schedule counts target rows
    /// only. Reference tensors stay borrowed for the session lifetime.
    pub fn new_with_references(
        transformer: &'a Transformer,
        conditioning: &'a Tensor,
        references: &[ReferenceImage<'a>],
        initial_latents: Tensor,
        config: &Config,
        steps: usize,
    ) -> Result<Self> {
        transformer.validate_inputs_with_references(&initial_latents, conditioning, references, 0.)?;
        ensure!(
            transformer.config().in_channels == transformer.config().out_channels,
            "Image 2.1 denoising requires matching latent and velocity channels"
        );
        let schedule = config.schedule(initial_latents.layout().dim(1), initial_latents.layout().dim(2), steps)?;
        Ok(Self {
            transformer,
            conditioning,
            references: references.to_vec(),
            state: schedule.start(initial_latents)?,
            prefix: None,
            max_cache_bytes: None,
        })
    }
    /// Enable request-local prefix reuse before the first advance. The limit
    /// covers retained BF16 K/V payload, not ordinary forward working memory.
    /// Enabling caching allocates nothing. The first advance builds a pending
    /// cache and publishes it only after the complete step succeeds.
    pub fn with_prefix_cache(mut self, max_cache_bytes: usize) -> Result<Self> {
        ensure!(
            self.state.step_index() == 0,
            "configure prefix caching before denoising starts"
        );
        let shapes = self
            .references
            .iter()
            .map(|reference| ReferenceShape {
                slots: reference.slots.clone(),
                geometry: [reference.latents.layout().dim(1), reference.latents.layout().dim(2)],
            })
            .collect::<Vec<_>>();
        let required = self
            .transformer
            .references_prefix_cache_bytes(self.conditioning.layout().dim(0), &shapes)?;
        ensure!(
            required <= max_cache_bytes,
            "Image 2.1 prefix needs {required} bytes, limit is {max_cache_bytes}"
        );
        self.max_cache_bytes = Some(max_cache_bytes);
        Ok(self)
    }
    pub fn prefix_cache(&self) -> Option<&PrefixCache<'a>> {
        self.prefix.as_ref()
    }
    pub fn state(&self) -> &EulerState {
        &self.state
    }
    pub fn into_latents(self) -> Tensor {
        self.state.into_sample()
    }
    /// Predict velocity and publish one complete Euler update. An error or
    /// cancelled future preserves the prior sample, cursor and committed prefix.
    pub async fn advance(&mut self) -> Result<()> {
        let time = self.state.next_timestep().context("Image 2.1 denoising is complete")?;
        let timestep = model_timestep(time)?;
        let (velocity, pending_prefix) = if let Some(prefix) = &self.prefix {
            (prefix.velocity(self.state.sample(), timestep).await?, None)
        } else if let Some(limit) = self.max_cache_bytes {
            let (velocity, prefix) = self
                .transformer
                .prefill_with_references(
                    self.state.sample(),
                    self.conditioning,
                    &self.references,
                    timestep,
                    limit,
                )
                .await?;
            (velocity, Some(prefix))
        } else {
            let velocity = self
                .transformer
                .velocity_with_references(self.state.sample(), self.conditioning, &self.references, timestep)
                .await?;
            (velocity, None)
        };
        self.state.advance(&velocity).await?;
        // Nothing fallible or asynchronous separates the Euler commit from
        // publication of the complete first-step prefix.
        if let Some(prefix) = pending_prefix {
            self.prefix = Some(prefix);
        }
        Ok(())
    }
}
