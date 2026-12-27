//! Explicit seeded construction state and shared host/device distribution fills.
use crate::operation::kernel::Kernel;
use crate::storage::Allocation;
use crate::{
    BF16,
    Cast,
    DType,
    Device,
    DynLayout,
    Result,
    Storage,
    TensorElement,
    TensorError,
    TensorMut,
    ValueSpec,
};
use anyhow::ensure;
use clumsy_compute::{
    TypedKernel,
    memory::Global,
};
use clumsy_kernels::data::arguments::{
    NormalArgs,
    RandomKernel,
    UniformArgs,
};
use std::{
    cell::{
        Cell,
        RefCell,
    },
    rc::Rc,
};
mod dropout;
pub use dropout::DropoutReplay;

thread_local! {
    static THREAD_DEFAULT: RefCell<Rng> = RefCell::new(Rng::new(entropy_seed()));
}

/// A per-thread seed drawn from the standard library's randomized hasher keys.
/// This is a convenience source for the thread default, not a cryptographic one.
fn entropy_seed() -> u64 {
    use std::hash::{
        BuildHasher,
        RandomState,
    };
    RandomState::new().hash_one(0x636c_756d_7379u64)
}

/// A seed and a shared next-stream counter. Clones continue the same sequence;
/// [`Rng::new`] starts an independent replay. To share the stream for this
/// thread, use [`Self::thread_default`].
///
/// Each nonempty random allocation reserves one stream after validation and
/// allocation. Empty tensors and zero-std normals consume none. Failed kernel
/// submissions may consume their reservation; stream IDs are never rolled back.
/// Reproducibility requires the same request order, shapes, and working dtype.
/// Dynamic providers need the corresponding DATA entry. Shared generators
/// assign streams in reservation order, not in the order futures are created.
#[derive(Clone, Debug)]
pub struct Rng {
    seed: u64,
    next_stream: Rc<Cell<u64>>,
}
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            next_stream: Rc::new(Cell::new(0)),
        }
    }
    pub fn seed(&self) -> u64 {
        self.seed
    }
    /// A handle to this thread's default generator. The first use on a thread
    /// seeds it from process entropy unless [`Self::seed_thread_default`] is
    /// called first. All handles share the stream counter until reseeding.
    /// Freeze a draw with [`TensorMut::into_tensor`] for read-only use.
    ///
    /// ```
    /// use clumsy_tensor::{DType, Device, Rng};
    /// # clumsy_runtime::block_on(async {
    /// Rng::seed_thread_default(7);
    /// let first = Rng::thread_default().normal(&[3], DType::F32, &Device::Cpu, 0., 1.).await?.into_tensor();
    /// Rng::seed_thread_default(7);
    /// let again = Rng::thread_default().normal(&[3], DType::F32, &Device::Cpu, 0., 1.).await?.into_tensor();
    /// assert_eq!(first.as_slice::<f32>()?.to_vec(), again.as_slice::<f32>()?.to_vec());
    /// assert_eq!(Rng::thread_default().position(), 1);
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// # })?;
    /// # Ok::<(), clumsy_tensor::Error>(())
    /// ```
    pub fn thread_default() -> Self {
        THREAD_DEFAULT.with(|rng| rng.borrow().clone())
    }
    /// Replace this thread's default generator with `Rng::new(seed)` at stream zero.
    /// Handles obtained earlier from [`Self::thread_default`] keep their previous
    /// sequence; obtain a new handle after reseeding to share the new one.
    pub fn seed_thread_default(seed: u64) {
        THREAD_DEFAULT.with(|rng| *rng.borrow_mut() = Self::new(seed));
    }
    pub fn position(&self) -> u64 {
        self.next_stream.get()
    }
    fn reserve(&self) -> Result<u64> {
        crate::capture::reject("RNG sequence advancement")?;
        let stream = self.position();
        let next = stream
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("random stream counter exhausted"))?;
        self.next_stream.set(next);
        Ok(stream)
    }

    /// Uniform arithmetic in F32 for F32/BF16, or F64 for F64. Parameters are
    /// converted once on the host; samples never pass through an F64 tensor.
    /// Working values lie in [min, max). Final BF16 rounding can include max.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "clumsy_tensor::rng::uniform"))]
    pub async fn uniform(
        &self,
        shape: &[usize],
        dtype: DType,
        device: &Device,
        min: f64,
        max: f64,
    ) -> Result<TensorMut> {
        let sampler = Sampler::uniform(dtype, min, max)?;
        sample(Source::Next(self), 0, shape, device, sampler).await
    }

    /// Box-Muller normal arithmetic in F32 for F32/BF16, or F64 for F64.
    /// BF16 converts once, at each final store. No intermediate tensor is made.
    /// The finite integer source gives finite standard-normal tail support.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "clumsy_tensor::rng::normal"))]
    pub async fn normal(
        &self,
        shape: &[usize],
        dtype: DType,
        device: &Device,
        mean: f64,
        std: f64,
    ) -> Result<TensorMut> {
        let sampler = Sampler::normal(dtype, mean, std)?;
        sample(Source::Next(self), 0, shape, device, sampler).await
    }
}

#[cfg(not(target_arch = "wasm32"))]
/// Samples `offset..` of stream `stream` under `seed`, in a fresh contiguous tensor of `shape`.
///
/// Sample `i` of a stream is a function of the seed, the stream, `i`, the element type and the
/// parameters, so a range filled here holds what the same range of a longer fill holds. No
/// generator is involved and none moves.
pub(crate) async fn addressed(
    seed: u64,
    stream: u64,
    offset: u64,
    shape: &[usize],
    device: &Device,
    sampler: Sampler,
) -> Result<TensorMut> {
    sample(Source::Given { seed, stream }, offset, shape, device, sampler).await
}

/// Where a fill takes its seed and stream from.
#[derive(Clone, Copy)]
enum Source<'a> {
    /// The next stream of a generator, reserved when the fill is bound.
    Next(&'a Rng),
    #[cfg(not(target_arch = "wasm32"))]
    /// A stream the caller names.
    Given { seed: u64, stream: u64 },
}

impl Source<'_> {
    fn seed(self) -> u64 {
        match self {
            Self::Next(rng) => rng.seed,
            #[cfg(not(target_arch = "wasm32"))]
            Self::Given { seed, .. } => seed,
        }
    }

    /// The stream the next [`Self::take`] gives.
    #[cfg(feature = "dynamic")]
    fn peek(self) -> u64 {
        match self {
            Self::Next(rng) => rng.position(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Given { stream, .. } => stream,
        }
    }

    fn take(self) -> Result<u64> {
        match self {
            Self::Next(rng) => rng.reserve(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Given { stream, .. } => Ok(stream),
        }
    }

    /// What a fill from this source does that a captured graph cannot replay.
    fn effect(self) -> &'static str {
        match self {
            Self::Next(_) => "RNG sequence advancement",
            #[cfg(not(target_arch = "wasm32"))]
            Self::Given { .. } => "an addressed random draw",
        }
    }
}

/// A distribution whose parameters passed the checks of the precision its samples are computed
/// in: F64 for an F64 tensor, F32 for F32 and BF16.
#[derive(Clone, Copy)]
pub(crate) enum Sampler {
    F64(Samples<f64>),
    F32(Samples<f32>),
    BF16(Samples<f32>),
}

impl Sampler {
    pub(crate) fn uniform(dtype: DType, min: f64, max: f64) -> Result<Self> {
        ensure!(
            min.is_finite() && max.is_finite() && min < max && (max - min).is_finite(),
            "uniform requires finite min < max and a finite span"
        );
        if dtype == DType::F64 {
            return Ok(Self::F64(Samples::Uniform { min, max }));
        }
        let (min, max) = (min as f32, max as f32);
        ensure!(
            min.is_finite() && max.is_finite() && min < max && (max - min).is_finite(),
            "uniform bounds must remain distinct and finite in F32"
        );
        match dtype {
            DType::F32 => Ok(Self::F32(Samples::Uniform { min, max })),
            DType::BF16 => Ok(Self::BF16(Samples::Uniform { min, max })),
            _ => Err(TensorError::UnsupportedOperation {
                operation: "random uniform",
                dtype,
            }
            .into()),
        }
    }

    pub(crate) fn normal(dtype: DType, mean: f64, std: f64) -> Result<Self> {
        ensure!(
            mean.is_finite() && std.is_finite() && std >= 0.,
            "normal requires finite mean and nonnegative finite std"
        );
        if dtype == DType::F64 {
            return Ok(Self::F64(Samples::Normal { mean, std }));
        }
        let requested_std = std;
        let (mean, std) = (mean as f32, std as f32);
        ensure!(
            mean.is_finite() && std.is_finite() && (requested_std == 0. || std > 0.),
            "normal parameters must be finite and positive std must remain positive in F32"
        );
        match dtype {
            DType::F32 => Ok(Self::F32(Samples::Normal { mean, std })),
            DType::BF16 => Ok(Self::BF16(Samples::Normal { mean, std })),
            _ => Err(TensorError::UnsupportedOperation {
                operation: "random normal",
                dtype,
            }
            .into()),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    /// Whether every sample is one value, so that a fill draws no random number.
    pub(crate) fn is_constant(self) -> bool {
        match self {
            Self::F64(samples) => samples.constant().is_some(),
            Self::F32(samples) | Self::BF16(samples) => samples.constant().is_some(),
        }
    }
}

/// Fill a fresh contiguous tensor of `shape` with samples `offset..` of the source's stream. A
/// normal of zero deviation is its mean everywhere and takes no stream.
async fn sample(
    source: Source<'_>,
    offset: u64,
    shape: &[usize],
    device: &Device,
    sampler: Sampler,
) -> Result<TensorMut> {
    match sampler {
        Sampler::F64(samples) => match samples.constant() {
            Some(mean) => TensorMut::full(mean, shape, device).await,
            None => generate::<f64>(source, offset, shape, device, samples).await,
        },
        Sampler::F32(samples) => match samples.constant() {
            Some(mean) => TensorMut::full(mean, shape, device).await,
            None => generate::<f32>(source, offset, shape, device, samples).await,
        },
        Sampler::BF16(samples) => match samples.constant() {
            Some(mean) => TensorMut::full(mean.conv::<BF16>(), shape, device).await,
            None => generate::<BF16>(source, offset, shape, device, samples).await,
        },
    }
}

async fn generate<T: TensorElement + RandomKernel>(
    source: Source<'_>,
    offset: u64,
    shape: &[usize],
    device: &Device,
    samples: Samples<T::Compute>,
) -> Result<TensorMut> {
    let layout = DynLayout::contiguous(shape).map_err(TensorError::from)?;
    let len = layout.numel();
    crate::execution::family::output_bytes(len, size_of::<T>())?;
    if len == 0 {
        // No kernel or RNG effect, including during graph capture.
        let allocation = Allocation::new_format(0, crate::StorageFormat::Dense(T::DTYPE), device.as_ref()).await?;
        // SAFETY: there are no values to initialize.
        return TensorMut::from_storage(unsafe { Storage::initialized(T::DTYPE, allocation) }, shape);
    }
    crate::capture::reject(source.effect())?;
    let output = ValueSpec {
        layout,
        offset: 0,
        dtype: T::DTYPE,
        format: crate::StorageFormat::Dense(T::DTYPE),
        owner: device.clone(),
    };
    let seed = source.seed();
    // SAFETY: these entries generate the entire contiguous destination from sample `offset`
    // on. Parameters have been checked in the working precision.
    unsafe {
        match samples {
            Samples::Uniform { min, max } => {
                fill(source, &output, T::UNIFORM, |out, stream| UniformArgs::<T, _> {
                    output: Global::new_mut(out),
                    len: len as u64,
                    seed,
                    stream,
                    offset,
                    min,
                    max,
                })
                .await
            }
            Samples::Normal { mean, std } => {
                fill(source, &output, T::NORMAL, |out, stream| NormalArgs::<T, _> {
                    output: Global::new_mut(out),
                    len: len as u64,
                    seed,
                    stream,
                    offset,
                    mean,
                    std,
                })
                .await
            }
        }
    }
}

/// # Safety
/// `bind` must build this entry's packet, initializing all of `output`
/// without reading it, for any stream ID.
async unsafe fn fill<T: TensorElement, A>(
    source: Source<'_>,
    output: &ValueSpec,
    entry: TypedKernel<A>,
    bind: impl Fn(*mut T, u64) -> A,
) -> Result<TensorMut> {
    let kernel = Kernel::new(&output.owner, &clumsy_kernels::DATA, &entry);
    #[cfg(feature = "dynamic")]
    if let Device::Dynamic(device) = &output.owner {
        // SAFETY: the entry writes the full fresh output; there are no reads.
        let allocation = unsafe {
            crate::operation::kernel::launch_reserved(
                &kernel,
                device,
                &[],
                output,
                || source.peek(),
                || source.take(),
                |_, out, stream| Ok(bind(out.dense()?, stream)),
            )
            .await?
        };
        // SAFETY: successful submission initializes all values on this owner.
        return TensorMut::from_storage(
            unsafe { Storage::initialized(T::DTYPE, allocation) },
            &output.layout.dims().collect::<Vec<_>>(),
        );
    }
    // SAFETY: the same packet initializes the full allocation. Native
    // bindings already run once, after allocation and before submission.
    let [result] = unsafe {
        kernel
            .allocate_mut(&[], [output.clone()], &[], &(), |_, out, _| {
                Ok(bind(out[0].dense()?, source.take()?))
            })
            .await?
    };
    Ok(result)
}

#[derive(Clone, Copy)]
pub(crate) enum Samples<C> {
    Uniform { min: C, max: C },
    Normal { mean: C, std: C },
}

impl<C: Copy + PartialEq + Default> Samples<C> {
    /// The value every sample has, when the distribution has no spread.
    fn constant(self) -> Option<C> {
        match self {
            Self::Normal { mean, std } if std == C::default() => Some(mean),
            _ => None,
        }
    }
}
