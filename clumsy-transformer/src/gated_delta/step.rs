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
// Changes: Rust tensor composition with optional specialized kernels.
use super::{
    dimensions,
    operand,
};
use anyhow::ensure;
use clumsy_compute::memory::Global;
use clumsy_kernels::{
    TRANSFORMER,
    transformer::gated_delta::{
        GatedDelta128Args,
        clumsy_gated_delta_step128_f32,
    },
};
use clumsy_tensor::operation::reduction;
use clumsy_tensor::{
    DType,
    DynLayout,
    Result,
    Tensor,
    ValueSpec,
    operation::kernel::Kernel,
};

mod derivatives;
#[cfg(test)]
mod tests;

/// One F32 recurrence, returning a fresh `(readout, next_state)`. State is
/// `[1,H,K,V]`, key and scaled query `[1,H,K,1]`, value and readout `[1,H,1,V]`,
/// exponentiated decay and beta `[1,H,1,1]`. The readout consumes the returned
/// state, including when it is selected as a differentiation target.
///
/// The native 128×128 kernel uses a fixed reduction tree. Untracked results
/// may round differently if eager reduction selects another tree. Tracking
/// requires matching reduction plans to use that specialization.
pub(crate) async fn step(
    state: &Tensor,
    key: &Tensor,
    query: &Tensor,
    value: &Tensor,
    decay: &Tensor,
    beta: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let [batch, heads, k, v] = dimensions(state)?;
    ensure!(
        batch == 1 && state.dtype() == DType::F32,
        "expected one lane of F32 DeltaNet state"
    );
    let readout = [1, heads, 1, v];
    let column = [1, heads, k, 1];
    let factor = [1, heads, 1, 1];
    for (tensor, dims) in [
        (key, column),
        (query, column),
        (value, readout),
        (decay, factor),
        (beta, factor),
    ] {
        operand(state, tensor, dims, DType::F32)?;
    }
    if k == 128
        && v == 128
        && let Some(pair) = fused_step([state, key, query, value, decay, beta]).await?
    {
        return Ok(pair);
    }
    let decayed = state.mul(decay).await?;
    let memory = reduction::sum_to_shape(&decayed.mul(key).await?, &readout).await?;
    let delta = value.sub(&memory).await?.mul(beta).await?;
    let next = decayed.add(&key.mul(&delta).await?).await?;
    let output = reduction::sum_to_shape(&next.mul(query).await?, &readout).await?;
    Ok((output, next))
}

async fn fused_step(inputs: [&Tensor; 6]) -> Result<Option<(Tensor, Tensor)>> {
    let state = inputs[0];
    let device = state.device();
    if !super::gpu_fusion(device) {
        return Ok(None);
    }
    let heads = state.layout().dim(1);
    let matrix = [1, heads, 128, 128];
    let readout = [1, heads, 1, 128];
    if inputs.iter().any(|t| !t.layout().is_contiguous()) || clumsy_tensor::capture::if_capture(|| Ok(()))?.is_some() {
        return Ok(None);
    }
    let tracked = inputs.iter().any(|t| t.requires_grad());
    if tracked {
        let Some(gpu) = device.native_gpu() else {
            return Ok(None);
        };
        if inputs
            .iter()
            .any(|t| t.gradient_spec().is_some_and(|g| g.dtype() != DType::F32))
            || !gated_delta_reduction(heads, gpu)?
        {
            return Ok(None);
        }
    }
    let owner = device.to_owned();
    let kernel = Kernel::new(&owner, &TRANSFORMER, &clumsy_gated_delta_step128_f32::TYPED);
    let result = clumsy_tensor::no_grad(async {
        // SAFETY: the checked contiguous extents cover each F32 access. Dense
        // binding applies view origins; the two fresh outputs never alias a
        // committed input state, and the entry initializes every element.
        unsafe {
            kernel
                .allocate(
                    &inputs,
                    [
                        ValueSpec::dense::<f32>(&readout, owner.clone())?,
                        ValueSpec::dense::<f32>(&matrix, owner.clone())?,
                    ],
                    &[],
                    &(),
                    |i, o, _| {
                        Ok(GatedDelta128Args {
                            state: Global::new(i[0].dense::<f32>()?),
                            key: Global::new(i[1].dense::<f32>()?),
                            query: Global::new(i[2].dense::<f32>()?),
                            value: Global::new(i[3].dense::<f32>()?),
                            decay: Global::new(i[4].dense::<f32>()?),
                            beta: Global::new(i[5].dense::<f32>()?),
                            next: Global::new_mut(o[1].dense::<f32>()?),
                            output: Global::new_mut(o[0].dense::<f32>()?),
                            heads: heads as u64,
                        })
                    },
                )
                .await
        }
    })
    .await;
    let [output, next] = match result {
        Err(e) if kernel.unavailable(&e) => return Ok(None),
        result => result?,
    };
    if tracked {
        Ok(Some(derivatives::record(output, next, inputs)?))
    } else {
        Ok(Some((output, next)))
    }
}

fn gated_delta_reduction(heads: usize, gpu: &clumsy_compute::launch::Gpu) -> Result<bool> {
    // Eager memory/readout products have fresh packed F32 matrix storage. Ask their actual reduction
    // owner whether it selects the fused forward's column tree, including the device's batch-grid limit.
    let layout = DynLayout::contiguous(&[1, heads, 128, 128])?;
    Ok(
        clumsy_kernels::reduce::PreparedReduce::new(&layout, &[1, heads, 1, 128])?
            .column_sum_plan::<f32>(gpu)
            .is_some(),
    )
}
