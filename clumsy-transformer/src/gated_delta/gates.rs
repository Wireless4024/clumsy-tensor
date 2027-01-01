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
    TypedKernel,
    memory::Global,
    ops::Sigmoid,
};
use clumsy_kernels::{
    TRANSFORMER,
    transformer::delta_gates::{
        DeltaGatesArgs,
        clumsy_delta_gates_bf16,
        clumsy_delta_gates_bf16_bias_bf16,
    },
};
use clumsy_tensor::{
    DType,
    Result,
    Tensor,
    TensorElement,
    ValueSpec,
    operation::kernel::Kernel,
};

/// Prepare `(g, beta)` from matching `[tokens, heads]` projections and per-head
/// vectors. `g = rate * softplus(a + dt_bias)` uses a signed rate or
/// `-exp(BF16(decay))` in F32, BF16 bias rounding and a linear branch above
/// 20. `beta = sigmoid(b)` retains the projection dtype.
pub(crate) async fn gates(
    a: &Tensor,
    b: &Tensor,
    dt_bias: &Tensor,
    decay: &Tensor,
    log_decay: bool,
) -> Result<(Tensor, Tensor)> {
    let shape @ [_, heads] = dimensions(a)?;
    operand(a, b, shape, a.dtype())?;
    operand(a, dt_bias, [heads], dt_bias.dtype())?;
    operand(a, decay, [heads], decay.dtype())?;
    let wide = match decay.dtype() {
        DType::F32 => decay,
        DType::BF16 => &decay.to_dtype(DType::F32).await?,
        _ => anyhow::bail!("invalid DeltaNet decay dtype"),
    };
    let inputs = [a, b, dt_bias, wide];
    let pair = match dt_bias.dtype() {
        DType::BF16 => fused(inputs, shape, log_decay, &clumsy_delta_gates_bf16_bias_bf16::TYPED).await?,
        DType::F32 => fused(inputs, shape, log_decay, &clumsy_delta_gates_bf16::TYPED).await?,
        _ => anyhow::bail!("invalid DeltaNet bias dtype"),
    };
    if let Some(pair) = pair {
        return Ok(pair);
    }
    let rate = if log_decay {
        let log = if decay.dtype() == DType::F32 {
            &decay.to_dtype(DType::BF16).await?.to_dtype(DType::F32).await?
        } else {
            wide
        };
        &log.exp().await?.neg().await?
    } else {
        wide
    };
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

async fn fused<B: TensorElement>(
    inputs: [&Tensor; 4],
    shape: [usize; 2],
    log_decay: bool,
    entry: &TypedKernel<DeltaGatesArgs<B>>,
) -> Result<Option<(Tensor, Tensor)>> {
    let [Ok(tokens), Ok(heads)] = shape.map(u32::try_from) else {
        return Ok(None);
    };
    let a = inputs[0];
    if a.dtype() != DType::BF16 || !super::untracked_fusion(&inputs)? {
        return Ok(None);
    }
    let owner = a.device().to_owned();
    let kernel = Kernel::new(&owner, &TRANSFORMER, entry);
    // SAFETY: dense bindings include view offsets. Each worker reads one
    // projection pair and its head's parameters, initializing the same
    // unique position in both disjoint, fresh outputs.
    let result = unsafe {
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
                        dt_bias: Global::new(i[2].dense::<B>()?),
                        decay: Global::new(i[3].dense::<f32>()?),
                        g: Global::new_mut(o[0].dense::<f32>()?),
                        beta: Global::new_mut(o[1].dense::<BF16>()?),
                        tokens,
                        heads,
                        log_decay: u32::from(log_decay),
                        sigmoid: Sigmoid::default(),
                    })
                },
            )
            .await
    };
    super::optional(&kernel, result.map(|[g, beta]| (g, beta)))
}
