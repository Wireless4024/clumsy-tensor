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
use super::dimensions;
use anyhow::{
    Context,
    ensure,
};
use clumsy_compute::{
    BF16,
    memory::Global,
    ops::Silu,
};
use clumsy_kernels::{
    TRANSFORMER,
    transformer::delta_qkv::{
        DeltaQkvArgs,
        clumsy_delta_silu_qkv_bf16,
    },
};
use clumsy_tensor::{
    DType,
    Result,
    Tensor,
    ValueSpec,
    operation::kernel::Kernel,
};

/// Optionally apply SiLU and split packed `[1, tokens, Q | K | V]` rows.
/// `[groups, heads_per_group, key_dim]` describes Q and K. Repeat each
/// group intact to reach `value_heads`, a multiple of the Q/K head count.
/// Returns contiguous `[1, tokens, value_heads, dim]` projections in file
/// order. Pass `None` for already activated rows.
pub(crate) async fn split_qkv(
    input: &Tensor,
    [groups, heads_per_group, key_dim]: [usize; 3],
    [value_heads, value_dim]: [usize; 2],
    silu: Option<Silu>,
) -> Result<(Tensor, Tensor, Tensor)> {
    let [batch, n, width] = dimensions(input)?;
    let heads = groups
        .checked_mul(heads_per_group)
        .context("DeltaNet head count overflow")?;
    ensure!(
        batch == 1 && heads > 0 && key_dim > 0 && value_dim > 0 && value_heads > 0 && value_heads.is_multiple_of(heads),
        "invalid DeltaNet packed head geometry"
    );
    let k = heads.checked_mul(key_dim).context("DeltaNet key width overflow")?;
    let v = value_heads
        .checked_mul(value_dim)
        .context("DeltaNet value width overflow")?;
    ensure!(
        k.checked_mul(2).and_then(|x| x.checked_add(v)) == Some(width),
        "incorrect DeltaNet QKV width"
    );
    let copies = value_heads / heads;
    let qk = [1, n, value_heads, key_dim];
    let value = [1, n, value_heads, value_dim];
    let mixed = if let Some(op) = silu {
        if let Some(triple) = fused(input, qk, value, [k, k / groups, copies], op).await? {
            return Ok(triple);
        }
        input.apply(op).await?
    } else {
        input.clone()
    };
    let repeat = async |start| -> Result<Tensor> {
        mixed
            .narrow(2, start, k)?
            .contiguous()
            .await?
            .reshape(&[n, groups, 1, k / groups])?
            .broadcast_as(&[n, groups, copies, k / groups])?
            .contiguous()
            .await?
            .reshape(&qk)
    };
    Ok((
        repeat(0).await?,
        repeat(k).await?,
        mixed.narrow(2, 2 * k, v)?.contiguous().await?.reshape(&value)?,
    ))
}

async fn fused(
    input: &Tensor,
    qk: [usize; 4],
    value: [usize; 4],
    [k, group_width, copies]: [usize; 3],
    silu: Silu,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    if input.dtype() != DType::BF16
        || !input.layout().is_contiguous()
        || input.requires_grad()
        || clumsy_tensor::capture::if_capture(|| Ok(()))?.is_some()
    {
        return Ok(None);
    }
    let [Ok(tokens), Ok(key_width), Ok(width), Ok(copies)] =
        [qk[1], k, input.layout().dim(2), copies].map(u32::try_from)
    else {
        return Ok(None);
    };
    let owner = input.device().to_owned();
    let kernel = Kernel::new(&owner, &TRANSFORMER, &clumsy_delta_silu_qkv_bf16::TYPED);
    if !kernel.native_available()? {
        return Ok(None);
    }
    let qk = ValueSpec::dense::<BF16>(&qk, owner.clone())?;
    let value = ValueSpec::dense::<BF16>(&value, owner.clone())?;
    // SAFETY: each packed row splits exactly into Q, K and V channels.
    // The group width is a positive divisor of k, so repeating each group
    // fills every Q/K output position once. All three outputs are fresh.
    let [q, k, v] = unsafe {
        kernel
            .allocate(&[input], [qk.clone(), qk, value], &[], &(), |i, o, _| {
                Ok(DeltaQkvArgs {
                    input: Global::new(i[0].dense::<BF16>()?),
                    query: Global::new_mut(o[0].dense::<BF16>()?),
                    key: Global::new_mut(o[1].dense::<BF16>()?),
                    value: Global::new_mut(o[2].dense::<BF16>()?),
                    tokens,
                    key_width,
                    width,
                    group_width: group_width as u32,
                    copies,
                    silu,
                })
            })
            .await
    }?;
    Ok(Some((q, k, v)))
}
