//! Explicit seeded construction state and shared host/device distribution fills.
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
};
use anyhow::ensure;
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
/// Rng::new(seed) starts an independent replay. The only implicit state is the
/// per-thread default used by [`Tensor::rand`](crate::Tensor::rand) and
/// [`Tensor::randn`](crate::Tensor::randn); see [`Self::thread_default`].
///
/// Each nonempty random allocation reserves one stream after validation and
/// allocation. Empty tensors and zero-std normals consume none. Failed kernel
/// submissions may consume their reservation; stream IDs are never rolled back.
/// Reproducibility requires the same request order, shapes, and working dtype.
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
    /// A handle to this thread's default generator, which [`Tensor::rand`](crate::Tensor::rand)
    /// and [`Tensor::randn`](crate::Tensor::randn) use. The first use on a thread seeds
    /// it from process entropy, so runs differ unless [`Self::seed_thread_default`] is
    /// called first. The handle shares the default's stream counter, so passing it to a
    /// builder keeps one sequence across explicit and implicit draws on this thread.
    ///
    /// ```
    /// use clumsy_tensor::{DType, Device, Rng, Tensor};
    /// # clumsy_runtime::block_on(async {
    /// Rng::seed_thread_default(7);
    /// let first = Tensor::randn(&[3], DType::F32, &Device::Cpu).await?;
    /// Rng::seed_thread_default(7);
    /// let again = Tensor::randn(&[3], DType::F32, &Device::Cpu).await?;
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
        ensure!(
            min.is_finite() && max.is_finite() && min < max && (max - min).is_finite(),
            "uniform requires finite min < max and a finite span"
        );
        if dtype == DType::F64 {
            return self.generate::<f64>(shape, device, Samples::Uniform { min, max });
        }
        let (min, max) = (min as f32, max as f32);
        ensure!(
            min.is_finite() && max.is_finite() && min < max && (max - min).is_finite(),
            "uniform bounds must remain distinct and finite in F32"
        );
        match dtype {
            DType::F32 => self.generate::<f32>(shape, device, Samples::Uniform { min, max }),
            DType::BF16 => self.generate::<BF16>(shape, device, Samples::Uniform { min, max }),
            _ => Err(TensorError::UnsupportedOperation {
                operation: "random uniform",
                dtype,
            }
            .into()),
        }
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
        ensure!(
            mean.is_finite() && std.is_finite() && std >= 0.,
            "normal requires finite mean and nonnegative finite std"
        );
        if dtype == DType::F64 {
            return if std == 0. {
                TensorMut::full(mean, shape, device).await
            } else {
                self.generate::<f64>(shape, device, Samples::Normal { mean, std })
            };
        }
        let requested_std = std;
        let (mean, std) = (mean as f32, std as f32);
        ensure!(
            mean.is_finite() && std.is_finite() && (requested_std == 0. || std > 0.),
            "normal parameters must be finite and positive std must remain positive in F32"
        );
        match dtype {
            DType::F32 => {
                if std == 0. {
                    TensorMut::full(mean, shape, device).await
                } else {
                    self.generate::<f32>(shape, device, Samples::Normal { mean, std })
                }
            }
            DType::BF16 => {
                if std == 0. {
                    TensorMut::full(mean.conv::<BF16>(), shape, device).await
                } else {
                    self.generate::<BF16>(shape, device, Samples::Normal { mean, std })
                }
            }
            _ => Err(TensorError::UnsupportedOperation {
                operation: "random normal",
                dtype,
            }
            .into()),
        }
    }

    fn generate<T: TensorElement + RandomKernel>(
        &self,
        shape: &[usize],
        device: &Device,
        samples: Samples<T::Compute>,
    ) -> Result<TensorMut> {
        let layout = DynLayout::contiguous(shape).map_err(TensorError::from)?;
        let len = layout.numel();
        let bytes = len
            .checked_mul(size_of::<T>())
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(TensorError::Layout(crate::LayoutError::ArithmeticOverflow))?;
        let mut allocation = Allocation::new(bytes, device.as_ref())?;
        if len != 0 {
            let stream_id = self.reserve()?;
            macro_rules! submit {
                ($output:expr, $submit:ident) => {
                    match samples {
                        Samples::Uniform { min, max } => {
                            let args = UniformArgs::<T, _> {
                                output: clumsy_compute::memory::Global::new_mut($output),
                                len: len as u64,
                                seed: self.seed,
                                stream: stream_id,
                                offset: 0,
                                min,
                                max,
                            };
                            $submit!(args);
                        }
                        Samples::Normal { mean, std } => {
                            let args = NormalArgs::<T, _> {
                                output: clumsy_compute::memory::Global::new_mut($output),
                                len: len as u64,
                                seed: self.seed,
                                stream: stream_id,
                                offset: 0,
                                mean,
                                std,
                            };
                            $submit!(args);
                        }
                    }
                };
            }
            match &mut allocation {
                #[cfg(feature = "dynamic")]
                Allocation::Dynamic(_) => {
                    return Err(TensorError::UnsupportedBackend {
                        operation: "random fill",
                    }
                    .into());
                }
                #[cfg(feature = "hip")]
                Allocation::Hip(allocation) => {
                    let device = allocation.device.clone();
                    device.context().bind_to_thread()?;
                    {
                        let (output, _guard) = allocation.write();
                        macro_rules! hip {
                            ($args:ident) => {
                                // SAFETY: `output` addresses this fresh, exclusive `len`-value allocation, and
                                // its write guard stays alive through the enqueue on the allocation's stream.
                                unsafe {
                                    device.launch(&clumsy_kernels::DATA, &$args.kernel(), &$args, &())?;
                                }
                            };
                        }
                        submit!(output as *mut T, hip);
                    }
                    device.context().check_err()?;
                }
                Allocation::Cpu(allocation) => {
                    macro_rules! cpu {
                        ($args:ident) => {
                            // SAFETY: `output` starts this fresh, exclusive, 64-byte-aligned allocation
                            // of `len` T values.
                            unsafe {
                                $args.kernel().dispatch($args);
                            }
                        };
                    }
                    submit!(allocation.as_mut_ptr().cast::<T>(), cpu);
                }
                #[cfg(feature = "cuda")]
                Allocation::Cuda(allocation) => {
                    let device = allocation.device.clone();
                    let stream = device.stream();
                    device.context().bind_to_thread()?;
                    let (output, _guard) = allocation.write();
                    macro_rules! cuda {
                        ($args:ident) => {
                            // SAFETY: `output` addresses this fresh, exclusive `len`-value allocation, and
                            // its write guard stays alive through the enqueue on the allocation's stream.
                            unsafe {
                                device.modules().borrow_mut().launch(
                                    &clumsy_kernels::DATA,
                                    stream,
                                    &$args.kernel(),
                                    &$args,
                                    &(),
                                )?;
                            }
                        };
                    }
                    submit!(output as *mut T, cuda);
                    device.context().check_err()?;
                }
            }
        }
        // SAFETY: the kernel wrote, or enqueued on the owner stream, all `len` values, and any error above
        // dropped the allocation unpublished.
        TensorMut::from_storage(unsafe { Storage::initialized(T::DTYPE, allocation) }, shape)
    }
}

#[derive(Clone, Copy)]
enum Samples<C> {
    Uniform { min: C, max: C },
    Normal { mean: C, std: C },
}
