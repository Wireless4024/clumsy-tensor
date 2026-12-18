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
use clumsy_compute::{
    BF16,
    memory::Global,
};
use clumsy_kernels::{
    TRANSFORMER,
    transformer::delta_conv::{
        DeltaConv4Args,
        clumsy_delta_conv4_bf16,
    },
};
use clumsy_tensor::operation::spatial;
use clumsy_tensor::operation::{
    creation,
    shape,
};
use clumsy_tensor::{
    Conv1dConfig,
    Conv1dPadding,
    DType,
    Result,
    Tensor,
    ValueSpec,
    operation::kernel::Kernel,
};

/// How much causal history to return alongside the convolution output.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum History {
    /// The final window, ready for the next call.
    Last,
    /// The initial window followed by every input row. A prefix of length
    /// `p` can commit the window starting at `p` without rerunning the block.
    All,
}

/// Depthwise causal convolution of `[1,N,C]` with `[C,1,K]` weights rounded
/// to the input dtype. Optional `[1,C,K]` history defaults to zeros.
/// Return pre-activation `[1,N,C]` and fresh `[1,C,K]` or `[1,C,K+N]` history.
pub(crate) async fn conv(
    input: &Tensor,
    weight: &Tensor,
    past: Option<&Tensor>,
    history: History,
) -> Result<(Tensor, Tensor)> {
    let [batch, n, c] = dimensions(input)?;
    let [channels, groups, k] = dimensions(weight)?;
    ensure!(
        batch == 1 && channels == c && groups == 1 && input.device().same_device(&weight.device()),
        "expected one DeltaNet lane and a [channels, 1, taps] weight on its device"
    );
    if let Some(past) = past {
        operand(input, past, [1, c, k], input.dtype())?;
    }
    if history == History::Last
        && k == 4
        && let Some(pair) = fused(input, weight, past).await?
    {
        return Ok(pair);
    }
    let rows = if let Some(past) = past {
        shape::cat(&[&past.transpose(1, 2)?, input], 1).await?
    } else {
        let padding = if history == History::All {
            k
        } else {
            k.saturating_sub(n)
        };
        if padding == 0 {
            input.clone()
        } else {
            let owner = input.device().to_owned();
            let zeros = if input.dtype() == DType::BF16 {
                creation::full(BF16::from_f32(0.), &[1, padding, c], &owner).await?
            } else {
                creation::full(0f32, &[1, padding, c], &owner).await?
            };
            shape::cat(&[&zeros, input], 1).await?
        }
    }
    .transpose(1, 2)?;
    let length = rows.dim(2)?;
    let output = spatial::conv1d(
        &rows,
        &weight.to_dtype(input.dtype()).await?,
        Conv1dConfig {
            groups: c,
            padding: Conv1dPadding::Causal,
            ..Default::default()
        },
    )
    .await?
    .narrow(2, length - n, n)?
    .transpose(1, 2)?;
    let next = match history {
        History::Last => rows.narrow(2, length - k, k)?.copy().await?,
        History::All => rows,
    };
    Ok((output, next))
}

async fn fused(input: &Tensor, weight: &Tensor, past: Option<&Tensor>) -> Result<Option<(Tensor, Tensor)>> {
    let n = input.layout().dim(1);
    let c = input.layout().dim(2);
    let (Ok(tokens), Ok(channels)) = (u32::try_from(n), u32::try_from(c)) else {
        return Ok(None);
    };
    if input.dtype() != DType::BF16
        || weight.dtype() != DType::F32
        || [input, weight]
            .into_iter()
            .chain(past)
            .any(|t| !t.layout().is_contiguous() || t.requires_grad())
        || clumsy_tensor::capture::if_capture(|| Ok(()))?.is_some()
    {
        return Ok(None);
    }
    let owner = input.device().to_owned();
    let kernel = Kernel::new(&owner, &TRANSFORMER, &clumsy_delta_conv4_bf16::TYPED);
    if !kernel.native_available()? {
        return Ok(None);
    }
    // SAFETY: the contiguous shapes cover every access after applying view
    // offsets. Without history the third input is unused. Both fresh outputs
    // are fully initialized and neither can overwrite a committed state.
    let [output, next] = unsafe {
        kernel
            .allocate(
                &[input, weight, past.unwrap_or(input)],
                [
                    ValueSpec::dense::<BF16>(&[1, n, c], owner.clone())?,
                    ValueSpec::dense::<BF16>(&[1, c, 4], owner.clone())?,
                ],
                &[],
                &(),
                |i, o, _| {
                    Ok(DeltaConv4Args {
                        input: Global::new(i[0].dense::<BF16>()?),
                        weight: Global::new(i[1].dense::<f32>()?),
                        past: Global::new(i[2].dense::<BF16>()?),
                        output: Global::new_mut(o[0].dense::<BF16>()?),
                        next: Global::new_mut(o[1].dense::<BF16>()?),
                        tokens,
                        channels,
                        has_past: u32::from(past.is_some()),
                    })
                },
            )
            .await
    }?;
    Ok(Some((output, next)))
}
