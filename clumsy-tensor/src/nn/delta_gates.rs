use crate::{
    DType,
    Result,
    StorageFormat,
    Tensor,
    ValueSpec,
    operation::kernel::Kernel,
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

impl Tensor {
    /// Prepare DeltaNet `(g, beta)` as fresh F32 and BF16 `[tokens, heads]` tensors.
    /// `self` and `b` are BF16 projections of that shape. The F32 `[heads]`
    /// vectors supply the bias (rounded through BF16) and the signed rate, not
    /// its logarithm. `g = rate * softplus(self + bias)` uses the linear branch
    /// above 20; `beta = sigmoid(b)` uses the configured sigmoid.
    ///
    /// Requires nonempty, untracked, dense contiguous inputs on one CPU, CUDA
    /// or HIP owner. Other inputs, forward capture or a missing transformer
    /// image or entry return `None`. Invalid images and launch errors propagate.
    pub async fn try_delta_gates(&self, b: &Self, dt_bias: &Self, rate: &Self) -> Result<Option<(Self, Self)>> {
        #[cfg(feature = "dynamic")]
        if matches!(self.device(), crate::DeviceRef::Dynamic(_)) {
            return Ok(None);
        }
        if self.layout().rank() != 2 {
            return Ok(None);
        }
        let shape = [self.layout().dim(0), self.layout().dim(1)];
        let [Ok(tokens), Ok(heads)] = shape.map(u32::try_from) else {
            return Ok(None);
        };
        let inputs = [self, b, dt_bias, rate];
        if tokens == 0
            || heads == 0
            || !b.layout().dims().eq(shape)
            || !dt_bias.layout().dims().eq([shape[1]])
            || !rate.layout().dims().eq([shape[1]])
            || !inputs
                .iter()
                .zip([DType::BF16, DType::BF16, DType::F32, DType::F32])
                .all(|(t, dtype)| {
                    t.format() == StorageFormat::Dense(dtype)
                        && t.layout().is_contiguous()
                        && !t.requires_grad()
                        && self.device().same_device(&t.device())
                })
            || crate::capture::if_capture(|| Ok(()))?.is_some()
        {
            return Ok(None);
        }
        let owner = self.device().to_owned();
        let kernel = Kernel::new(&owner, &TRANSFORMER, &clumsy_delta_gates_bf16::TYPED);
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
        };
        match result {
            Ok([g, beta]) => Ok(Some((g, beta))),
            Err(error) if kernel.entry_missing(&error) => Ok(None),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            Err(error) if matches!(error.downcast_ref::<clumsy_kernels::MissingImage>(), Some(e) if e.0 == TRANSFORMER.name()) => {
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }
}
