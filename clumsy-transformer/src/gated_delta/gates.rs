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
use clumsy_compute::{
    BF16,
    memory::Global,
    ops::Sigmoid,
};
use clumsy_kernels::{
    TRANSFORMER,
    transformer::delta_gates::{
        DeltaGatesArgs,
        clumsy_delta_gates_bf16,
    },
};
use clumsy_tensor::{
    DType,
    Result,
    Tensor,
    ValueSpec,
    operation::kernel::Kernel,
};

/// Prepare `(g, beta)` from matching `[tokens, heads]` projections and per-head
/// vectors. `g = rate * softplus(a + dt_bias)` uses the signed F32 rate, BF16
/// bias rounding and a linear branch above 20. `beta = sigmoid(b)` retains
/// the projection dtype.
pub(crate) async fn gates(a: &Tensor, b: &Tensor, dt_bias: &Tensor, rate: &Tensor) -> Result<(Tensor, Tensor)> {
    let shape @ [_, heads] = dimensions(a)?;
    operand(a, b, shape, a.dtype())?;
    operand(a, dt_bias, [heads], dt_bias.dtype())?;
    anyhow::ensure!(
        matches!(dt_bias.dtype(), DType::BF16 | DType::F32),
        "invalid DeltaNet bias dtype"
    );
    operand(a, rate, [heads], DType::F32)?;
    if let Some(pair) = fused(a, b, dt_bias, rate).await? {
        return Ok(pair);
    }
    let beta = b.sigmoid().await?;
    let bias = dt_bias.to_dtype(DType::BF16).await?.to_dtype(DType::F32).await?;
    let x = a.to_dtype(DType::F32).await?.add(&bias).await?;
    let threshold = Tensor::from_slice_on(&[20f32], &[], &a.device().to_owned()).await?;
    let softplus = x
        .gt(&threshold)
        .await?
        .where_cond(&x, &x.exp().await?.log1p().await?)
        .await?;
    Ok((rate.mul(&softplus).await?, beta))
}

async fn fused(a: &Tensor, b: &Tensor, dt_bias: &Tensor, rate: &Tensor) -> Result<Option<(Tensor, Tensor)>> {
    let shape = [a.layout().dim(0), a.layout().dim(1)];
    let [Ok(tokens), Ok(heads)] = shape.map(u32::try_from) else {
        return Ok(None);
    };
    let inputs = [a, b, dt_bias, rate];
    if a.dtype() != DType::BF16
        || dt_bias.dtype() != DType::F32
        || inputs.iter().any(|t| !t.layout().is_contiguous() || t.requires_grad())
        || clumsy_tensor::capture::if_capture(|| Ok(()))?.is_some()
    {
        return Ok(None);
    }
    let owner = a.device().to_owned();
    let kernel = Kernel::new(&owner, &TRANSFORMER, &clumsy_delta_gates_bf16::TYPED);
    if !kernel.native_available()? {
        return Ok(None);
    }
    // SAFETY: dense bindings include view offsets. Each worker reads one
    // projection pair and its head's parameters, initializing the same
    // unique position in both disjoint, fresh outputs.
    let [g, beta] = unsafe {
        kernel
            .allocate(
                &inputs,
                [
                    ValueSpec::dense::<f32>(&shape, owner.clone())?,
                    ValueSpec::dense::<BF16>(&shape, owner.clone())?,
                ],
                &[],
                &(),
                |i, o, _| {
                    Ok(DeltaGatesArgs {
                        a: Global::new(i[0].dense::<BF16>()?),
                        b: Global::new(i[1].dense::<BF16>()?),
                        dt_bias: Global::new(i[2].dense::<f32>()?),
                        rate: Global::new(i[3].dense::<f32>()?),
                        g: Global::new_mut(o[0].dense::<f32>()?),
                        beta: Global::new_mut(o[1].dense::<BF16>()?),
                        tokens,
                        heads,
                        sigmoid: Sigmoid::default(),
                    })
                },
            )
            .await
    }?;
    Ok(Some((g, beta)))
}
