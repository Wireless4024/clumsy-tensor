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
        self.apply_with(input, None).await.map(|(value, _)| value)
    }
    async fn apply_with(&self, input: &Tensor, rng: Option<&Rng>) -> Result<(Tensor, Self)> {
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
            #[cfg(feature = "dynamic")]
            if let crate::DeviceRef::Dynamic(device) = input.device() {
                return Err(crate::execution::dynamic::unsupported(
                    device,
                    "dropout of a tracked input",
                ));
            }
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
        let rng = rng.filter(|_| self.len != 0 && self.probability < 1.);
        async fn run<T: TensorElement + DropoutKernel>(
            input: &Tensor,
            replay: &DropoutReplay,
            cutoff: u64,
            scale: f64,
            rng: Option<&Rng>,
        ) -> Result<(Tensor, DropoutReplay)>
        where
            f64: CastImpl<T::Compute>,
        {
            let position = || rng.map_or(replay.stream, Rng::position);
            let used = Cell::new(position());
            let reserve = || -> Result<u64> {
                if let Some(rng) = rng {
                    used.set(rng.reserve()?);
                }
                Ok(used.get())
            };
            let packet = |source, output, stream| DropoutArgs::<T, _> {
                source: Global::new(source),
                output: Global::new_mut(output),
                len: input.numel() as u64,
                seed: replay.seed,
                stream,
                offset: 0,
                cutoff,
                scale: scale.conv::<T::Compute>(),
            };
            let layout = DynLayout::contiguous(input.layout())?;
            let a = match input.device() {
                #[cfg(feature = "dynamic")]
                crate::DeviceRef::Dynamic(device) => {
                    let output = crate::ValueSpec {
                        layout: layout.clone(),
                        offset: 0,
                        dtype: T::DTYPE,
                        format: crate::StorageFormat::Dense(T::DTYPE),
                        owner: input.device().to_owned(),
                    };
                    let entry = T::KERNEL;
                    let kernel = crate::operation::kernel::Kernel::new(&output.owner, &clumsy_kernels::DATA, &entry);
                    // SAFETY: source is contiguous unless cutoff is 2^32,
                    // when no source lane is read. Every output is written.
                    unsafe {
                        crate::operation::kernel::launch_reserved(
                            &kernel,
                            device,
                            &[input],
                            &output,
                            position,
                            reserve,
                            |i, o, stream| Ok(packet(i[0].dense()?, o.dense()?, stream)),
                        )
                        .await?
                    }
                }
                _ => family::launch_fallible(
                    family::Family::Data,
                    &[input],
                    family::output_bytes(input.numel(), size_of::<T>())?,
                    &[],
                    T::KERNEL,
                    "dropout",
                    |p, out, _| Ok(packet(p[0] as *const T, out as *mut T, reserve()?)),
                )?,
            };
            let result = Tensor::from_storage(
                // SAFETY: both launches write all len values, including +0
                // for discarded lanes, before publication on the input owner.
                unsafe { Storage::initialized(T::DTYPE, a) },
                layout,
                0,
            )?;
            Ok((
                result,
                DropoutReplay {
                    stream: used.get(),
                    ..*replay
                },
            ))
        }
        let (result, replay) = match input.dtype() {
            DType::F32 => run::<f32>(&source, self, cutoff, scale, rng).await,
            DType::F64 => run::<f64>(&source, self, cutoff, scale, rng).await,
            DType::F16 => run::<crate::F16>(&source, self, cutoff, scale, rng).await,
            DType::BF16 => run::<crate::BF16>(&source, self, cutoff, scale, rng).await,
            _ => unreachable!(),
        }?;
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
    /// On dynamic providers, non-identity dropout and replay require an
    /// untracked input or `no_grad` and the corresponding DATA entry.
    pub async fn dropout(&self, input: &Tensor, probability: f64) -> Result<(Tensor, DropoutReplay)> {
        DropoutReplay::new(self.seed(), 0, input.numel(), probability)?
            .apply_with(input, Some(self))
            .await
    }
}
