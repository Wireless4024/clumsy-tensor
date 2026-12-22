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
    ops::Silu,
};
use clumsy_kernels::TRANSFORMER;
use clumsy_kernels::transformer::delta_norm::{
    DeltaGatedNormArgs,
    DeltaNormArgs,
    DeltaNormBackwardArgs,
    clumsy_delta_gated_norm128_bf16,
    clumsy_delta_norm128_bf16_f32,
    clumsy_delta_norm128_bf16_f32_backward,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::reduction;
use clumsy_tensor::{
    DType,
    DeviceRef,
    DynLayout,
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

/// Normalize `[1, tokens, heads, width]` queries or keys into head-major F32.
/// Each row is multiplied by `rsqrt(sum(x²) + 1e-6)`. The native BF16
/// specialization supports a first-order VJP with F32 cotangents only.
pub(crate) async fn normalize(input: &Tensor) -> Result<Tensor> {
    let [batch, n, h, width] = dimensions(input)?;
    ensure!(batch == 1, "DeltaNet normalization expects a single lane");
    if let Some(output) = fused_norm(input).await? {
        return Ok(output);
    }
    // Coalesce the retained axes before the F32 row reduction.
    let rows = input
        .permute(&[0, 2, 1, 3])?
        .to_dtype(DType::F32)
        .await?
        .contiguous()
        .await?
        .reshape(&[n * h, width])?;
    let inverse = reduction::sum_to_shape(&rows.sqr().await?, &[n * h, 1])
        .await?
        .add_scalar(1e-6f32)
        .await?
        .rsqrt()
        .await?;
    rows.mul(&inverse).await?.reshape(&[1, h, n, width])
}

async fn fused_norm(input: &Tensor) -> Result<Option<Tensor>> {
    let device = input.device();
    if !super::gpu_fusion(device) {
        return Ok(None);
    }
    let (Ok(tokens), Ok(heads)) = (
        u32::try_from(input.layout().dim(1)),
        u32::try_from(input.layout().dim(2)),
    ) else {
        return Ok(None);
    };
    let (n, h) = (tokens as usize, heads as usize);
    // Short blocks use a different eager reduction tree.
    if n.saturating_mul(h) < 16
        || input.format() != StorageFormat::Dense(DType::BF16)
        || !input.layout().is_contiguous()
        || input.layout().dim(3) != 128
        || clumsy_tensor::capture::if_capture(|| Ok(()))?.is_some()
    {
        return Ok(None);
    }
    let owner = device.to_owned();
    let kernel = Kernel::new(&owner, &TRANSFORMER, &clumsy_delta_norm128_bf16_f32::TYPED);
    let output = if input.requires_grad() {
        let Some(gpu) = device.native_gpu() else {
            return Ok(None);
        };
        if input.gradient_spec().is_none_or(|g| g.dtype() != DType::F32)
            || !delta_norm_reduction(n * h, gpu)?
            || !kernel.native_available()?
        {
            return Ok(None);
        }
        // Resolve the adjoint before publishing a tracked result. An older
        // forward-only image can still serve inference.
        let entry = &clumsy_delta_norm128_bf16_f32_backward::TYPED;
        if !Kernel::new(&owner, &TRANSFORMER, entry).native_available()? {
            return Ok(None);
        }
        // The plan only reads row counts. Reject an inadmissible launch now,
        // not after publishing a producer with an unusable adjoint.
        owner.plan(
            &TRANSFORMER,
            entry,
            &DeltaNormBackwardArgs {
                input: Global::new(core::ptr::null()),
                gradient: Global::new(core::ptr::null()),
                output: Global::new_mut(core::ptr::null_mut()),
                tokens,
                heads,
            },
            &(),
        )?;
        invoke(DeltaNorm128 { tokens, heads }, core::array::from_ref(input)).await?
    } else {
        match delta_norm_forward(input, tokens, heads).await {
            Err(e) if kernel.unavailable(&e) => return Ok(None),
            result => result?,
        }
    };
    Ok(Some(output))
}

/// RMS-normalize `[rows, width]` in F32, scale with `[width]` weights,
/// then apply the SiLU of a matching gate. Normalized values, weights and
/// their product round to the input dtype before the F32 gate multiply.
/// The output has the input dtype. `epsilon` must be positive and finite.
pub(crate) async fn gated_norm(input: &Tensor, weight: &Tensor, gate: &Tensor, epsilon: f32) -> Result<Tensor> {
    let [rows, width] = dimensions(input)?;
    ensure!(epsilon.is_finite() && epsilon > 0., "invalid DeltaNet RMS epsilon");
    operand(input, gate, [rows, width], input.dtype())?;
    operand(input, weight, [width], weight.dtype())?;
    ensure!(
        matches!(weight.dtype(), DType::F32 | DType::BF16),
        "invalid DeltaNet RMS weight dtype"
    );
    if let Some(output) = fused_gated_norm(input, weight, gate, epsilon).await? {
        return Ok(output);
    }
    let unit = creation::full(1f32, &[width], &input.device().to_owned()).await?;
    let normalized = clumsy_tensor::operation::normalization::rms_norm(
        &input.to_dtype(DType::F32).await?,
        &unit,
        f64::from(epsilon),
    )
    .await?
    .to_dtype(input.dtype())
    .await?;
    let scaled = weight.to_dtype(input.dtype()).await?.mul(&normalized).await?;
    scaled
        .to_dtype(DType::F32)
        .await?
        .mul(&gate.to_dtype(DType::F32).await?.silu().await?)
        .await?
        .to_dtype(input.dtype())
        .await
}

async fn fused_gated_norm(input: &Tensor, weight: &Tensor, gate: &Tensor, epsilon: f32) -> Result<Option<Tensor>> {
    let device = input.device();
    if input.layout().dim(1) != 128 || (!matches!(device, DeviceRef::Cpu) && !super::gpu_fusion(device)) {
        return Ok(None);
    }
    let Ok(rows) = u32::try_from(input.layout().dim(0)) else {
        return Ok(None);
    };
    let inputs = [input, weight, gate];
    if input.dtype() != DType::BF16
        || weight.dtype() != DType::F32
        || inputs.iter().any(|t| !t.layout().is_contiguous() || t.requires_grad())
        || clumsy_tensor::capture::if_capture(|| Ok(()))?.is_some()
    {
        return Ok(None);
    }
    let owner = device.to_owned();
    let kernel = Kernel::new(&owner, &TRANSFORMER, &clumsy_delta_gated_norm128_bf16::TYPED);
    // SAFETY: dense bindings include the view origins. Each subgroup reads
    // one full row and the shared weight vector, and initializes a disjoint
    // row of the fresh output, including when inputs alias each other.
    let result = unsafe {
        kernel
            .allocate(
                &inputs,
                [ValueSpec::dense::<BF16>(&[rows as usize, 128], owner.clone())?],
                &[],
                &(),
                |i, o, _| {
                    Ok(DeltaGatedNormArgs {
                        input: Global::new(i[0].dense::<BF16>()?),
                        weight: Global::new(i[1].dense::<f32>()?),
                        gate: Global::new(i[2].dense::<BF16>()?),
                        output: Global::new_mut(o[0].dense::<BF16>()?),
                        rows,
                        epsilon,
                        silu: Silu::default(),
                    })
                },
            )
            .await
    };
    match result {
        Ok([output]) => Ok(Some(output)),
        Err(e) if kernel.unavailable(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

fn delta_norm_reduction(rows: usize, gpu: &clumsy_compute::launch::Gpu) -> Result<bool> {
    // The eager squared and gradient products are freshly packed F32 [rows, 128]. Their alignment and
    // shape, not the BF16 input's physical origin, select the canonical consecutive-four reduction.
    let layout = DynLayout::contiguous(&[rows, 128])?;
    Ok(clumsy_kernels::reduce::PreparedReduce::new(&layout, &[rows, 1])?
        .column_sum_plan::<f32>(gpu)
        .is_some())
}

async fn delta_norm_forward(input: &Tensor, tokens: u32, heads: u32) -> Result<Tensor> {
    let owner = input.device().to_owned();
    let kernel = Kernel::new(&owner, &TRANSFORMER, &clumsy_delta_norm128_bf16_f32::TYPED);
    // SAFETY: admission or managed resolve checked the complete contiguous BF16 extent. Binding applies
    // its logical origin. The fresh head-major F32 output is disjoint and each row has one writer.
    let [output] = unsafe {
        kernel
            .allocate(
                &[input],
                [ValueSpec::dense::<f32>(
                    &[1, heads as usize, tokens as usize, 128],
                    owner.clone(),
                )?],
                &[],
                &(),
                |i, o, _| {
                    Ok(DeltaNormArgs {
                        input: Global::new(i[0].dense::<BF16>()?),
                        output: Global::new_mut(o[0].dense::<f32>()?),
                        tokens,
                        heads,
                    })
                },
            )
            .await?
    };
    Ok(output)
}

struct DeltaNorm128 {
    tokens: u32,
    heads: u32,
}
impl Operation for DeltaNorm128 {
    const KEY: &'static str = "clumsy.function.delta_norm128";
    const INPUTS: &'static [&'static str] = &["input"];
}
struct DeltaNormBackward {
    input: Saved,
    tokens: u32,
    heads: u32,
}
impl TensorOperation<1, 1> for DeltaNorm128 {
    type Output = Tensor;
    type Backward = DeltaNormBackward;
    fn resolve(&self, [input]: &[ValueSpec; 1], [gradient]: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 1]> {
        anyhow::ensure!(
            self.tokens != 0
                && self.heads != 0
                && input.format == StorageFormat::Dense(DType::BF16)
                && input.layout.is_contiguous()
                && input
                    .layout
                    .dims()
                    .eq([1, self.tokens as usize, self.heads as usize, 128]),
            "delta norm128 requires contiguous dense BF16 input [1,N,H,128]"
        );
        anyhow::ensure!(
            gradient.as_ref().is_none_or(|g| g.dtype() == DType::F32),
            "delta norm128 requires F32 cotangents"
        );
        let dims = [1, self.heads as usize, self.tokens as usize, 128];
        Ok([OutputSpec {
            value: ValueSpec::dense::<f32>(&dims, input.owner.clone())?,
            cotangent: Some(GradientSpec::dense::<f32>(&dims, input.owner.clone())?),
        }])
    }
    async fn forward(
        self,
        [input]: &[Tensor; 1],
        cx: ForwardContext<'_>,
    ) -> Result<Forward<Tensor, DeltaNormBackward>> {
        let output = delta_norm_forward(input, self.tokens, self.heads).await?;
        cx.finish(output, |save| {
            Ok(DeltaNormBackward {
                input: save.input(0)?,
                tokens: self.tokens,
                heads: self.heads,
            })
        })
    }
}
impl Vjp<1, 1> for DeltaNormBackward {
    async fn gradients(
        &self,
        cx: &BackwardContext<'_>,
        [gradient]: &[Option<&Tensor>; 1],
        [needed]: [bool; 1],
    ) -> Result<[Contribution; 1]> {
        if !needed {
            return Ok([Contribution::Unrequested]);
        }
        let Some(gradient) = gradient else {
            return Ok([Contribution::Zero]);
        };
        let input = cx.value(&self.input)?;
        let gradient = gradient.contiguous().await?;
        let owner = input.device().to_owned();
        let kernel = Kernel::new(&owner, &TRANSFORMER, &clumsy_delta_norm128_bf16_f32_backward::TYPED);
        // SAFETY: resolve fixes the primal and cotangent domains; the engine validates seed owner, shape and
        // dtype. The saved BF16 input retains its checked extent/origin and contiguous packs logical F32 seeds.
        // Each head-major seed row maps bijectively to a fresh token-major output row, disjoint from both inputs.
        let [output] = unsafe {
            kernel
                .allocate(
                    &[&input, &gradient],
                    [ValueSpec::dense::<f32>(
                        &[1, self.tokens as usize, self.heads as usize, 128],
                        owner.clone(),
                    )?],
                    &[],
                    &(),
                    |i, o, _| {
                        Ok(DeltaNormBackwardArgs {
                            input: Global::new(i[0].dense::<BF16>()?),
                            gradient: Global::new(i[1].dense::<f32>()?),
                            output: Global::new_mut(o[0].dense::<f32>()?),
                            tokens: self.tokens,
                            heads: self.heads,
                        })
                    },
                )
                .await?
        };
        Ok([Contribution::Value(output)])
    }
}
