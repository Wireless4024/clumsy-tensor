//! Explicit replay descriptor, not a stored mask or a global random stream.
use super::Rng;
use crate::execution::family;
use crate::{
    Cast,
    CastImpl,
    DType,
    DynLayout,
    Result,
    Storage,
    Tensor,
    TensorElement,
};
use anyhow::ensure;
use clumsy_compute::memory::Global;
use clumsy_kernels::data::dropout::{
    DropoutArgs,
    DropoutKernel,
};
use std::cell::Cell;

/// Replays an elementwise mask in logical row-major order. Any shape with the
/// same element count is allowed. Four raw Philox words per counter, independent
/// of dtype/device/launch; drop when word/2^32 < p. No device allocations retained.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DropoutReplay {
    seed: u64,
    stream: u64,
    len: usize,
    probability: f64,
}
impl DropoutReplay {
    pub fn new(seed: u64, stream: u64, len: usize, probability: f64) -> Result<Self> {
        ensure!(
            probability.is_finite() && (0. ..=1.).contains(&probability),
            "dropout probability must be finite and in [0,1]"
        );
        Ok(Self {
            seed,
            stream,
            len,
            probability,
        })
    }
    pub fn seed(&self) -> u64 {
        self.seed
    }
    pub fn stream(&self) -> u64 {
        self.stream
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn probability(&self) -> f64 {
        self.probability
    }
    /// Apply the exact saved mask and scale without advancing any Rng. Backward
    /// uses this same operation on its cotangent, without a mask Tensor.
    /// Matching F32/F64 cotangents can retain a graph for repeated derivatives
    /// conditional on this replay; F16/BF16 keep their F32 first-order rule.
    pub async fn apply(&self, input: &Tensor) -> Result<Tensor> {
        self.apply_with(input, || Ok(self.stream)).await.map(|(value, _)| value)
    }
    async fn apply_with(&self, input: &Tensor, reserve: impl Fn() -> Result<u64>) -> Result<(Tensor, Self)> {
        input.storage().require_dense("dropout")?;
        ensure!(input.numel() == self.len, "dropout replay element count differs");
        ensure!(
            matches!(input.dtype(), DType::F32 | DType::F64 | DType::F16 | DType::BF16),
            "dropout requires F32/F64/F16/BF16"
        );
        crate::capture::reject("dropout capture is not implemented")?;
        if self.probability == 0. {
            return Ok((input.clone(), *self));
        }
        let gradient = if crate::autograd::recording() && input.requires_grad() {
            let gradient = if input.dtype() == DType::F64 {
                crate::spec::services::<f64>()
            } else {
                crate::spec::services::<f32>()
            };
            let actual = input.backprop().expect("tracked dropout input").gradient.dtype;
            if actual != gradient.dtype {
                return Err(crate::TensorError::UnsupportedGradient {
                    operation: "dropout",
                    expected: gradient.dtype,
                    actual,
                }
                .into());
            }
            Some(gradient)
        } else {
            None
        };
        let source = if self.probability == 1. {
            input.clone()
        } else {
            input.contiguous().await?
        };
        let cutoff = (self.probability * 4_294_967_296.).ceil() as u64;
        let scale = if self.probability == 1. {
            0.
        } else {
            1. / (1. - self.probability)
        };
        let used = Cell::new(self.stream);
        let reserve = || {
            let id = if self.len != 0 && self.probability < 1. {
                reserve()?
            } else {
                self.stream
            };
            used.set(id);
            Ok(id)
        };
        fn run<T: TensorElement + DropoutKernel>(
            input: &Tensor,
            replay: &DropoutReplay,
            cutoff: u64,
            scale: f64,
            reserve: impl Fn() -> Result<u64>,
        ) -> Result<Tensor>
        where
            f64: CastImpl<T::Compute>,
        {
            let a = family::launch_fallible(
                family::Family::Data,
                &[input],
                family::output_bytes(input.numel(), size_of::<T>())?,
                &[],
                T::KERNEL,
                "dropout",
                |p, out, _| {
                    Ok(DropoutArgs {
                        source: Global::new(p[0] as *const T),
                        output: Global::new_mut(out as *mut T),
                        len: input.numel() as u64,
                        seed: replay.seed,
                        stream: reserve()?,
                        offset: 0,
                        cutoff,
                        scale: scale.conv::<T::Compute>(),
                    })
                },
            )?;
            let shape = input.layout().dims().collect::<Vec<_>>();
            Tensor::from_storage(
                // SAFETY: launch_fallible returns a fresh allocation of numel T values; the dropout entry's
                // four-lane groups from offset 0 write every index below len (+0 for dropped lanes), inline on
                // CPU or enqueued on the input owner's stream.
                unsafe { Storage::initialized(T::DTYPE, a) },
                DynLayout::contiguous(&shape)?,
                0,
            )
        }
        let result = match input.dtype() {
            DType::F32 => run::<f32>(&source, self, cutoff, scale, reserve),
            DType::F64 => run::<f64>(&source, self, cutoff, scale, reserve),
            DType::F16 => run::<crate::F16>(&source, self, cutoff, scale, reserve),
            DType::BF16 => run::<crate::BF16>(&source, self, cutoff, scale, reserve),
            _ => unreachable!(),
        }?;
        let replay = Self {
            stream: used.get(),
            ..*self
        };
        let result = if let Some(gradient) = gradient {
            let rule = DropoutBackward {
                replay,
                graph: matches!(input.dtype(), DType::F32 | DType::F64),
            };
            crate::operation::record::record_single(result, [source], rule, gradient)?
        } else {
            result
        };
        Ok((result, replay))
    }
}
#[derive(Debug)]
struct DropoutBackward {
    replay: DropoutReplay,
    graph: bool,
}
impl crate::operation::record::SingleRule<1> for DropoutBackward {
    fn key(&self) -> &'static str {
        "dropout"
    }
    fn names(&self) -> &'static [&'static str] {
        &["input"]
    }
    fn graph(&self) -> bool {
        self.graph
    }
    fn supports_jvp(&self, _: bool) -> bool {
        self.graph
    }
    async fn tangent(&self, _: &[Tensor; 1], _: &Tensor, [tangent]: &[Option<&Tensor>; 1]) -> Result<Option<Tensor>> {
        match tangent {
            Some(tangent) => Ok(Some(self.replay.apply(tangent).await?)),
            None => Ok(None),
        }
    }
    async fn backward(
        &self,
        _: &[Tensor; 1],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut crate::operation::GradientSink<'_>,
    ) -> Result<()> {
        // Keep the seed's history and the kernel's discarded-lane +0 branch.
        // Replay holds no Rng handle, so every reverse order uses the saved stream.
        sink.contribute(0, crate::operation::Contribution::Value(self.replay.apply(grad).await?))
            .await
    }
}
impl Rng {
    /// Inverted elementwise dropout plus a replay descriptor. Consumes one stream
    /// for nonempty 0<p<1 after validation/input preparation/output allocation.
    /// Empty inputs and p=0/1 consume none. A failed submission may consume its
    /// reservation. Evaluation mode should skip this call; no global train flag.
    pub async fn dropout(&self, input: &Tensor, probability: f64) -> Result<(Tensor, DropoutReplay)> {
        DropoutReplay::new(self.seed(), 0, input.numel(), probability)?
            .apply_with(input, || self.reserve())
            .await
    }
}
