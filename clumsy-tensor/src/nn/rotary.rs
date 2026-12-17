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

impl Tensor {
    /// Try a single-position, partial split-half rotary transform on a native GPU:
    /// `[1,H,256]` input and `[1,1,32]` cosine/sine. All three must be
    /// contiguous dense BF16 on the same device. Returns fresh packed heads;
    /// first-order tracking of the input supports F32 cotangents with frozen factors.
    /// Ineligible inputs, tracked factors, other cotangents, forward capture or an
    /// image without a required entry yield `None`. An unavailable module, invalid
    /// image, ABI mismatch or launch failure is an error. Higher-order VJP, JVP and
    /// Taylor propagation are not supported by this BF16 specialization.
    pub async fn try_cached_rotary64(&self, cos: &Tensor, sin: &Tensor) -> Result<Option<Self>> {
        let inputs = [self, cos, sin];
        if matches!(self.device(), crate::DeviceRef::Cpu)
            || self.layout().rank() != 3
            || self.layout().dim(0) != 1
            || self.layout().dim(2) != 256
            || !cos.layout().dims().eq([1, 1, 32])
            || !sin.layout().dims().eq([1, 1, 32])
            || cos.requires_grad()
            || sin.requires_grad()
            || !inputs.iter().all(|t| {
                t.format() == StorageFormat::Dense(DType::BF16)
                    && t.layout().is_contiguous()
                    && self.device().same_device(&t.device())
            })
            || crate::capture::if_capture(|| Ok(()))?.is_some()
        {
            return Ok(None);
        }
        let owner = self.device().to_owned();
        let heads = self.layout().dim(1);
        let Ok(count @ 1..) = u32::try_from(heads) else {
            return Ok(None);
        };
        let result = if self.requires_grad() {
            if self.gradient_spec().is_none_or(|spec| spec.dtype() != DType::F32) {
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
                &[self.clone(), cos.clone(), sin.clone()],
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
