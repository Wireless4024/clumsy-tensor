//! Concrete flow-matching schedules and request-local latent state.
// Adapted from Hugging Face Diffusers d9586a3dc62cce5091bdb7cff981d725f4a6dfe5,
// schedulers/scheduling_flow_match_euler_discrete.py.
// Copyright 2025 Stability AI, Katherine Crowson and The HuggingFace Team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: one deterministic exponential-shift/terminal-stretch profile,
// checked immutable schedule, ordinary Tensor operations, and atomic state publication.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Result,
    Tensor,
};

/// Uniform initial sigmas from 1 to 1/steps, exponential shifting, terminal
/// stretching and an appended zero. No stochastic or per-token schedule modes.
#[derive(Clone, Debug)]
pub struct FlowMatchEuler {
    sigmas: Vec<f32>,
    timesteps: Vec<f32>,
}
impl FlowMatchEuler {
    /// Construct the dynamic schedule in the reference's F32 operation order.
    /// `mu` is the already computed resolution shift; raw timesteps use the
    /// supplied training scale. Supports 2..=num_train_timesteps inference steps.
    /// A single step cannot undergo terminal stretching without division by zero.
    pub fn new(steps: usize, mu: f64, shift_terminal: f64, num_train_timesteps: u32) -> Result<Self> {
        ensure!(
            steps >= 2 && steps <= num_train_timesteps as usize,
            "FlowMatch Euler requires 2..=num_train_timesteps inference steps"
        );
        ensure!(mu.is_finite(), "FlowMatch Euler shift must be finite");
        ensure!(
            shift_terminal.is_finite() && shift_terminal > 0. && shift_terminal < 1.,
            "FlowMatch Euler terminal must be in (0,1)"
        );
        let exponential = mu.exp() as f32;
        ensure!(
            exponential.is_finite() && exponential > 0.,
            "FlowMatch Euler shift is outside F32 range"
        );
        let endpoint = 1. / steps as f64;
        let spacing = (endpoint - 1.) / (steps - 1) as f64;
        let mut sigmas = Vec::new();
        sigmas.try_reserve_exact(steps.checked_add(1).context("schedule extent overflow")?)?;
        for index in 0..steps {
            // NumPy linspace forms an F64 grid and pins its final endpoint,
            // then the scheduler casts the supplied grid to F32.
            let sigma = if index + 1 == steps {
                endpoint
            } else {
                index as f64 * spacing + 1.
            } as f32;
            let inverse_offset = 1. / sigma - 1.;
            sigmas.push(exponential / (exponential + inverse_offset));
        }
        let scale = (1. - sigmas[steps - 1]) / (1. - shift_terminal) as f32;
        ensure!(
            scale.is_finite() && scale > 0.,
            "FlowMatch Euler terminal stretch is degenerate"
        );
        for sigma in &mut sigmas {
            *sigma = 1. - (1. - *sigma) / scale;
        }
        // The computed last sampled sigma is retained, including its F32
        // rounding. The subsequent exact zero is a separate final update.
        Self::from_samples(sigmas, num_train_timesteps)
    }

    /// Construct the Euler trajectory from already shifted, nonterminal samples.
    pub(crate) fn from_samples(mut sigmas: Vec<f32>, num_train_timesteps: u32) -> Result<Self> {
        let steps = sigmas.len();
        ensure!(
            (2..=num_train_timesteps as usize).contains(&steps),
            "invalid Euler sample count"
        );
        sigmas.push(0.);
        ensure!(
            sigmas[0] == 1.
                && sigmas
                    .windows(2)
                    .all(|pair| pair[0].is_finite() && pair[0] > pair[1] && pair[0] <= 1. && pair[1] >= 0.),
            "FlowMatch Euler sigmas must be finite and strictly descending to zero"
        );
        let mut timesteps = Vec::new();
        timesteps.try_reserve_exact(steps)?;
        timesteps.extend(sigmas[..steps].iter().map(|sigma| sigma * num_train_timesteps as f32));
        Ok(Self { sigmas, timesteps })
    }
    /// Includes the appended terminal zero; length is num_steps + 1.
    pub fn sigmas(&self) -> &[f32] {
        &self.sigmas
    }
    /// Raw scheduler times, before any model-specific conversion.
    pub fn timesteps(&self) -> &[f32] {
        &self.timesteps
    }
    pub fn num_steps(&self) -> usize {
        self.timesteps.len()
    }
    /// Begin a fresh request. The supplied tensor is retained but never modified
    /// in place; each successful update publishes an independent allocation.
    pub fn start(self, sample: Tensor) -> Result<EulerState> {
        validate_sample(&sample)?;
        Ok(EulerState {
            schedule: self,
            sample,
            step_index: 0,
        })
    }
}

fn validate_sample(sample: &Tensor) -> Result<()> {
    ensure!(
        sample.quantization().is_none() && matches!(sample.dtype(), DType::BF16 | DType::F32),
        "Euler samples must be dense BF16 or F32"
    );
    ensure!(
        sample.layout().rank() > 0 && sample.numel() > 0,
        "Euler samples must be nonempty nonscalar tensors"
    );
    ensure!(!sample.requires_grad(), "Euler state supports inference only");
    Ok(())
}

/// One request's current sample and cursor. Failed or cancelled updates leave
/// both unchanged. This owns no model weights, conditioning or global state.
pub struct EulerState {
    schedule: FlowMatchEuler,
    sample: Tensor,
    step_index: usize,
}
impl EulerState {
    pub fn schedule(&self) -> &FlowMatchEuler {
        &self.schedule
    }
    pub fn sample(&self) -> &Tensor {
        &self.sample
    }
    pub fn step_index(&self) -> usize {
        self.step_index
    }
    pub fn is_complete(&self) -> bool {
        self.step_index == self.schedule.num_steps()
    }
    pub fn next_timestep(&self) -> Option<f32> {
        self.schedule.timesteps.get(self.step_index).copied()
    }
    pub fn into_sample(self) -> Tensor {
        self.sample
    }

    /// Advance with velocity of exactly the sample's shape, dtype and device.
    /// Coefficient/product round in the velocity dtype; the addition uses F32,
    /// then returns to that dtype. This preserves Torch's 0D-scalar promotion
    /// for BF16 velocity as well as its ordinary F32 update, without fused FMA.
    pub async fn advance(&mut self, velocity: &Tensor) -> Result<()> {
        ensure!(!self.is_complete(), "Euler schedule is complete");
        validate_sample(velocity)?;
        ensure!(velocity.shape() == self.sample.shape(), "Euler velocity shape mismatch");
        ensure!(velocity.dtype() == self.sample.dtype(), "Euler velocity dtype mismatch");
        ensure!(
            velocity.device().same_device(&self.sample.device()),
            "Euler velocity device mismatch"
        );
        let dtype = self.sample.dtype();
        let delta = self.schedule.sigmas[self.step_index + 1] - self.schedule.sigmas[self.step_index];
        let coefficient = Tensor::from_slice_on(&[delta], &[], &self.sample.device().to_owned())
            .await?
            .to_dtype(dtype)
            .await?;
        let scaled = velocity.mul(&coefficient).await?.to_dtype(DType::F32).await?;
        let next = self
            .sample
            .to_dtype(DType::F32)
            .await?
            .add(&scaled)
            .await?
            .to_dtype(dtype)
            .await?;
        // Tensor operations enqueue native work. Observe its completion/error
        // before publishing the sample and cursor as one completed update.
        next.device().synchronize().await?;
        self.sample = next;
        self.step_index += 1;
        Ok(())
    }
}
