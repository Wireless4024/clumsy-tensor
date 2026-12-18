// Adapted from Hugging Face Transformers 5.20.1; see THIRD_PARTY_NOTICES.md.
// Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
// Copyright 2024 The GLM & ZhipuAI team and HuggingFace Inc. team. All rights reserved.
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
use crate::operation::shape;
use crate::{
    DType,
    GradientSpec,
    OutputSpec,
    Result,
    StorageFormat,
    Tensor,
    ValueSpec,
    operation::{
        BackwardContext,
        Contribution,
        Forward,
        ForwardContext,
        Operation,
        Saved,
        TensorOperation,
        Vjp,
        invoke,
        kernel::Kernel,
    },
};
use clumsy_compute::{
    BF16,
    memory::Global,
};
use clumsy_kernels::NN;
use clumsy_kernels::nn::rotary::{
    Rotary64Args,
    Rotary64BackwardArgs,
    clumsy_rotary64_head256_bf16,
    clumsy_rotary64_head256_bf16_backward_f32,
};

/// Rotate the first `2 * half` channels of `[tokens, heads, width]` using
/// matching `[tokens, 1, half]` factors. All operands share a dense BF16,
/// F32 or F64 dtype and device. The remaining channels pass through unchanged.
///
/// `cached_decode` distinguishes generated tokens from prompt rows, including
/// single-row prompts. The BF16 decode specialization supports first-order
/// F32 input cotangents with frozen factors. An absent entry uses ordinary
/// operations; an absent NN module, invalid image or launch failure is an error.
pub async fn rotary_split_half(input: &Tensor, cos: &Tensor, sin: &Tensor, cached_decode: bool) -> Result<Tensor> {
    let width = input.dim(2)?;
    let half = cos.dim(2)?;
    let tokens = input.dim(0)?;
    anyhow::ensure!(
        input.rank() == 3
            && half <= width / 2
            && matches!(
                input.format(),
                StorageFormat::Dense(DType::BF16 | DType::F32 | DType::F64)
            )
            && [cos, sin].iter().all(|t| t.layout().dims().eq([tokens, 1, half])
                && input.format() == t.format()
                && input.device().same_device(&t.device())),
        "invalid split-half rotary input or factors"
    );
    if cached_decode && let Some(output) = fused(input, cos, sin).await? {
        return Ok(output);
    }
    let left = input.narrow(2, 0, half)?;
    let right = input.narrow(2, half, half)?;
    let first = left.mul(cos).await?.add(&right.neg().await?.mul(sin).await?).await?;
    let second = right.mul(cos).await?.add(&left.mul(sin).await?).await?;
    shape::cat(&[&first, &second, &input.narrow(2, half * 2, width - half * 2)?], 2).await
}

async fn fused(input: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Option<Tensor>> {
    let inputs = [input, cos, sin];
    if matches!(input.device(), crate::DeviceRef::Cpu)
        || input.layout().dim(0) != 1
        || input.layout().dim(2) != 256
        || cos.layout().dim(2) != 32
        || input.dtype() != DType::BF16
        || cos.requires_grad()
        || sin.requires_grad()
        || !inputs.iter().all(|t| t.layout().is_contiguous())
        || crate::capture::if_capture(|| Ok(()))?.is_some()
    {
        return Ok(None);
    }
    let owner = input.device().to_owned();
    let heads = input.layout().dim(1);
    let Ok(count @ 1..) = u32::try_from(heads) else {
        return Ok(None);
    };
    let result = if input.requires_grad() {
        if input.gradient_spec().is_none_or(|spec| spec.dtype() != DType::F32) {
            return Ok(None);
        }
        let entry = &clumsy_rotary64_head256_bf16_backward_f32::TYPED;
        let backward = Kernel::new(&owner, &NN, entry);
        // Resolve the adjoint before recording the producer. Shader offers
        // need resource offsets even for the future contiguous cotangent.
        let planned = match &owner {
            #[cfg(feature = "dynamic")]
            crate::Device::Dynamic(device) => {
                let grad = ValueSpec::dense::<f32>(&[1, heads, 256], owner.clone())?;
                backward.offered_fresh(device, &[cos, sin], &[grad.clone(), grad], |i, o, _| {
                    Ok(Rotary64BackwardArgs {
                        gradient: Global::new(o[0].dense::<f32>()?),
                        cos: Global::new(i[0].dense()?),
                        sin: Global::new(i[1].dense()?),
                        output: Global::new_mut(o[1].dense()?),
                        heads: count,
                    })
                })
            }
            _ => owner
                .plan(
                    &NN,
                    entry,
                    &Rotary64BackwardArgs {
                        gradient: Global::new(core::ptr::null()),
                        cos: Global::new(core::ptr::null()),
                        sin: Global::new(core::ptr::null()),
                        output: Global::new_mut(core::ptr::null_mut()),
                        heads: count,
                    },
                    &(),
                )
                .map(drop),
        };
        if let Err(error) = planned {
            #[cfg(feature = "dynamic")]
            if error.is::<clumsy_kernels::backend::UnsupportedOperation>() {
                return Ok(None);
            }
            return if backward.entry_missing(&error) {
                Ok(None)
            } else {
                Err(error)
            };
        }
        invoke(
            CachedRotary64 { heads: count },
            &[input.clone(), cos.clone(), sin.clone()],
        )
        .await
    } else {
        forward_kernel(inputs, count).await
    };
    let kernel = Kernel::new(&owner, &NN, &clumsy_rotary64_head256_bf16::TYPED);
    match result {
        Ok(output) => Ok(Some(output)),
        Err(error) if kernel.entry_missing(&error) => Ok(None),
        #[cfg(feature = "dynamic")]
        Err(error) if error.is::<clumsy_kernels::backend::UnsupportedOperation>() => Ok(None),
        Err(error) => Err(error),
    }
}

async fn forward_kernel(inputs: [&Tensor; 3], heads: u32) -> Result<Tensor> {
    let owner = inputs[0].device().to_owned();
    let kernel = Kernel::new(&owner, &NN, &clumsy_rotary64_head256_bf16::TYPED);
    // SAFETY: the public admission or managed resolve checks contiguous BF16 views at their logical origins.
    // Each pair of channels has a unique writer in the fresh [1, heads, 256] output, disjoint from all inputs.
    let [output] = unsafe {
        kernel
            .allocate(
                &inputs,
                [ValueSpec::dense::<BF16>(&[1, heads as usize, 256], owner.clone())?],
                &[],
                &(),
                |i, o, _| {
                    Ok(Rotary64Args {
                        input: Global::new(i[0].dense::<BF16>()?),
                        cos: Global::new(i[1].dense::<BF16>()?),
                        sin: Global::new(i[2].dense::<BF16>()?),
                        output: Global::new_mut(o[0].dense::<BF16>()?),
                        heads,
                    })
                },
            )
            .await?
    };
    Ok(output)
}

struct CachedRotary64 {
    heads: u32,
}
impl Operation for CachedRotary64 {
    const KEY: &'static str = "clumsy.function.cached_rotary64";
    const INPUTS: &'static [&'static str] = &["input", "cos", "sin"];
}
struct Backward {
    cos: Saved,
    sin: Saved,
    heads: u32,
}
impl TensorOperation<3, 1> for CachedRotary64 {
    type Output = Tensor;
    type Backward = Backward;
    fn resolve(&self, inputs: &[ValueSpec; 3], gradients: &[Option<GradientSpec>; 3]) -> Result<[OutputSpec; 1]> {
        let dims = [1, self.heads as usize, 256];
        anyhow::ensure!(
            self.heads != 0
                && inputs[0].layout.dims().eq(dims)
                && inputs[1..].iter().all(|value| value.layout.dims().eq([1, 1, 32]))
                && inputs.iter().all(|value| {
                    value.format == StorageFormat::Dense(DType::BF16)
                        && value.layout.is_contiguous()
                        && value.owner.same_device(&inputs[0].owner)
                }),
            "cached rotary64 requires contiguous same-owner BF16 input [1,H,256] and factors [1,1,32]"
        );
        anyhow::ensure!(
            gradients[0].as_ref().is_none_or(|g| g.dtype() == DType::F32) && gradients[1..].iter().all(Option::is_none),
            "cached rotary64 requires an F32 input cotangent and frozen factors"
        );
        Ok([OutputSpec {
            value: ValueSpec::dense::<BF16>(&dims, inputs[0].owner.clone())?,
            cotangent: Some(GradientSpec::dense::<f32>(&dims, inputs[0].owner.clone())?),
        }])
    }
    async fn forward(
        self,
        [input, cos, sin]: &[Tensor; 3],
        cx: ForwardContext<'_>,
    ) -> Result<Forward<Tensor, Backward>> {
        let output = forward_kernel([input, cos, sin], self.heads).await?;
        cx.finish(output, |save| {
            Ok(Backward {
                cos: save.input(1)?,
                sin: save.input(2)?,
                heads: self.heads,
            })
        })
    }
}
impl Vjp<3, 1> for Backward {
    async fn gradients(
        &self,
        cx: &BackwardContext<'_>,
        [grad]: &[Option<&Tensor>; 1],
        needed: [bool; 3],
    ) -> Result<[Contribution; 3]> {
        let mut result = needed.map(|needed| {
            if needed {
                Contribution::Zero
            } else {
                Contribution::Unrequested
            }
        });
        let Some(grad) = grad.filter(|_| needed[0]) else {
            return Ok(result);
        };
        let cos = cx.value(&self.cos)?;
        let sin = cx.value(&self.sin)?;
        let grad = grad.contiguous().await?;
        let owner = grad.device().to_owned();
        let kernel = Kernel::new(&owner, &NN, &clumsy_rotary64_head256_bf16_backward_f32::TYPED);
        // SAFETY: resolve fixed the output cotangent domain [1, heads, 256] in F32. The engine validates the seed,
        // contiguous packs its logical values, and the saved factors retain the checked BF16 extent/origins.
        // Each pair has a unique writer in the fresh, disjoint F32 destination.
        let [output] = unsafe {
            kernel
                .allocate(
                    &[&grad, &cos, &sin],
                    [ValueSpec::dense::<f32>(&[1, self.heads as usize, 256], owner.clone())?],
                    &[],
                    &(),
                    |i, o, _| {
                        Ok(Rotary64BackwardArgs {
                            gradient: Global::new(i[0].dense::<f32>()?),
                            cos: Global::new(i[1].dense::<BF16>()?),
                            sin: Global::new(i[2].dense::<BF16>()?),
                            output: Global::new_mut(o[0].dense::<f32>()?),
                            heads: self.heads,
                        })
                    },
                )
                .await?
        };
        result[0] = Contribution::Value(output);
        Ok(result)
    }
}
