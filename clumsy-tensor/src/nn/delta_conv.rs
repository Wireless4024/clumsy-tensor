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
};
use clumsy_kernels::{
    TRANSFORMER,
    transformer::delta_conv::{
        DeltaConv4Args,
        clumsy_delta_conv4_bf16,
    },
};

impl Tensor {
    /// Four-tap DeltaNet convolution of BF16 `[1, tokens, channels]` with
    /// F32 `[channels, 1, 4]` weights rounded to BF16 before multiplication.
    /// Returns the token-major output before activation and fresh BF16
    /// `[1, channels, 4]` history. Absent history starts with zeros.
    ///
    /// Only untracked, contiguous inputs on one CPU, CUDA or HIP owner are
    /// eligible. Other inputs, forward capture and unavailable transformer
    /// entries return `None`. Invalid images and execution errors propagate.
    pub async fn try_delta_conv4(&self, weight: &Self, past: Option<&Self>) -> Result<Option<(Self, Self)>> {
        #[cfg(feature = "dynamic")]
        if matches!(self.device(), crate::DeviceRef::Dynamic(_)) {
            return Ok(None);
        }
        if self.layout().rank() != 3 || self.layout().dim(0) != 1 {
            return Ok(None);
        }
        let n = self.layout().dim(1);
        let c = self.layout().dim(2);
        let (Ok(tokens), Ok(channels)) = (u32::try_from(n), u32::try_from(c)) else {
            return Ok(None);
        };
        let dense = |t: &Tensor, dtype| {
            t.format() == StorageFormat::Dense(dtype)
                && t.layout().is_contiguous()
                && !t.requires_grad()
                && self.device().same_device(&t.device())
        };
        if n == 0
            || c == 0
            || !dense(self, DType::BF16)
            || !dense(weight, DType::F32)
            || !weight.layout().dims().eq([c, 1, 4])
            || past.is_some_and(|p| !dense(p, DType::BF16) || !p.layout().dims().eq([1, c, 4]))
            || crate::capture::if_capture(|| Ok(()))?.is_some()
        {
            return Ok(None);
        }
        let owner = self.device().to_owned();
        let kernel = Kernel::new(&owner, &TRANSFORMER, &clumsy_delta_conv4_bf16::TYPED);
        // SAFETY: the contiguous shapes cover every access after applying view
        // offsets. Without history the third input is unused. Both fresh outputs
        // are fully initialized and neither can overwrite a committed state.
        let result = unsafe {
            kernel
                .allocate(
                    &[self, weight, past.unwrap_or(self)],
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
        };
        match result {
            Ok([output, next]) => Ok(Some((output, next))),
            Err(error) if kernel.entry_missing(&error) => Ok(None),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            Err(error) if matches!(error.downcast_ref::<clumsy_kernels::MissingImage>(), Some(e) if e.0 == TRANSFORMER.name()) => {
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }
}
