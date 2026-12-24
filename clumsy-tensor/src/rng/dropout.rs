//! Explicit replay descriptor, not a stored mask or a global random stream.
use super::Rng;
use crate::execution::family;
use crate::operation::{
    Contribution,
    GradientSink,
    WriteMode,
    kernel::Kernel,
};
use crate::{
    Cast,
    CastImpl,
    DType,
    DynLayout,
    Result,
    Storage,
    Tensor,
    TensorElement,
    TensorMut,
};
use anyhow::ensure;
use clumsy_compute::{
    element::packet::{
        Axes,
        Dividers,
    },
    memory::Global,
    prepared_axes::PreparedAxes,
};
use clumsy_kernels::data::dropout::{
    DropoutArgs,
    DropoutKernel,
    backward::{
        BackwardArgs,
        BackwardKernel,
    },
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
    fn packet<T: DropoutKernel>(&self, source: *const T, output: *mut T, stream: u64) -> DropoutArgs<T, T::Compute>
    where
        f64: CastImpl<T::Compute>,
    {
        let scale = if self.probability == 1. {
            0.
        } else {
            1. / (1. - self.probability)
        };
        DropoutArgs {
            source: Global::new(source),
            output: Global::new_mut(output),
            len: self.len as u64,
            seed: self.seed,
            stream,
            offset: 0,
            cutoff: (self.probability * 4_294_967_296.).ceil() as u64,
            scale: scale.conv::<T::Compute>(),
        }
    }
    async fn write<T: TensorElement + BackwardKernel>(
        &self,
        grad: &Tensor,
        axes: Axes<4>,
        target: &mut TensorMut,
        mode: WriteMode,
    ) -> Result<()>
    where
        f64: CastImpl<T>,
    {
        let owner = grad.device().to_owned();
        // SAFETY: the validated seed and sink have the recorded element count.
        // The prepared strides project logical indices into the seed view, or
        // the seed is flat (or unread). The binding applies its origin and
        // checks that the initialized dense destination is disjoint.
        unsafe {
            if axes.is_contiguous() && mode == WriteMode::Overwrite {
                // The forward packet already does exactly this job.
                return Kernel::new(&owner, &clumsy_kernels::DATA, &T::KERNEL)
                    .write_into(&[grad], &mut [target], &[], &(), |i, o, _| {
                        Ok(self.packet(i[0].dense::<T>()?, o[0].dense()?, self.stream))
                    })
                    .await;
            }
            Kernel::new(&owner, &clumsy_kernels::DATA, &T::BACKWARD)
                .write_into(&[grad], &mut [target], &[], &(), |i, o, _| {
                    Ok(BackwardArgs {
                        replay: self.packet(i[0].dense::<T>()?, o[0].dense()?, self.stream),
                        axes,
                        add: u32::from(mode == WriteMode::Add),
                    })
                })
                .await
        }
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
            // A narrow forward needs a separate F32 replay entry. Check it
            // before packing or reserving a stream, not on the first backward.
            #[cfg(feature = "dynamic")]
            if let crate::DeviceRef::Dynamic(device) = input.device()
                && self.len != 0
                && gradient.dtype != input.dtype()
            {
                crate::execution::dynamic::planned_kernel::<f32, _>(
                    device,
                    &clumsy_kernels::DATA,
                    f32::KERNEL,
                    self.packet::<f32>(core::ptr::null(), core::ptr::null_mut(), self.stream),
                    &[0, 1],
                    self.len,
                )?;
            }
            Some(gradient)
        } else {
            None
        };
        let source = if self.probability == 1. {
            // The kernel writes +0 without reading even a strided source.
            input.clone()
        } else {
            input.contiguous().await?
        };
        let rng = rng.filter(|_| self.len != 0 && self.probability < 1.);
        async fn run<T: TensorElement + DropoutKernel>(
            input: &Tensor,
            replay: &DropoutReplay,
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
                    let kernel = Kernel::new(&output.owner, &clumsy_kernels::DATA, &entry);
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
                            |i, o, stream| Ok(replay.packet::<T>(i[0].dense()?, o.dense()?, stream)),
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
                    |p, out, _| Ok(replay.packet(p[0] as *const T, out as *mut T, reserve()?)),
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
            DType::F32 => run::<f32>(&source, self, rng).await,
            DType::F64 => run::<f64>(&source, self, rng).await,
            DType::F16 => run::<crate::F16>(&source, self, rng).await,
            DType::BF16 => run::<crate::BF16>(&source, self, rng).await,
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
    async fn backward(&self, _: &[Tensor; 1], _: &Tensor, grad: &Tensor, sink: &mut GradientSink<'_>) -> Result<()> {
        // Recorded replay must retain the seed's history. Dynamic devices
        // have the forward replay packet, not the native add/strided packet.
        let composed = crate::autograd::recording();
        #[cfg(feature = "dynamic")]
        let composed = composed || matches!(grad.device(), crate::DeviceRef::Dynamic(_));
        if composed {
            return sink
                .contribute(0, Contribution::Value(self.replay.apply(grad).await?))
                .await;
        }
        let layout = grad.layout();
        let (grad, axes) = if self.replay.probability == 1. || layout.is_contiguous() {
            (grad.clone(), Axes::flat())
        } else {
            match PreparedAxes::normalized::<{ Axes::<4>::CAPACITY }>(
                layout,
                |i| [layout.stride(i)],
                |dims, strides| Axes::inline(dims, strides, Dividers::CountAndSpans),
            )? {
                PreparedAxes::Inline(axes) if axes.has_narrow_dividers() => (grad.clone(), axes),
                _ => (grad.contiguous().await?, Axes::flat()),
            }
        };
        sink.write(0, async |target, mode| match grad.dtype() {
            DType::F32 => self.replay.write::<f32>(&grad, axes, target, mode).await,
            DType::F64 => self.replay.write::<f64>(&grad, axes, target, mode).await,
            _ => unreachable!("validated dropout cotangent"),
        })
        .await
    }
}
impl Rng {
    /// Inverted elementwise dropout plus a replay descriptor. Consumes one stream
    /// for nonempty 0<p<1 after validation/input preparation/output allocation.
    /// Empty inputs and p=0/1 consume none. A failed submission may consume its
    /// reservation. Evaluation mode should skip this call; no global train flag.
    /// Dynamic providers replay the saved stream on the cotangent. Tracked
    /// F16/BF16 inputs also require the F32 DATA entry for that replay.
    pub async fn dropout(&self, input: &Tensor, probability: f64) -> Result<(Tensor, DropoutReplay)> {
        DropoutReplay::new(self.seed(), 0, input.numel(), probability)?
            .apply_with(input, Some(self))
            .await
    }
}
