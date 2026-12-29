//! One CUDA execution stream and its context-local loaded-kernel cache.
use crate::Result;
use anyhow::Context;
use clumsy_compute::{
    TypedKernel,
    launch::{
        Gpu,
        KernelResources,
        LaunchDecision,
    },
};
use clumsy_gpu_driver::{
    CompletionMode,
    DeviceOptions,
};
use clumsy_kernels::ModuleRuntime;
use clumsy_kernels::cuda::{
    CudaContext,
    CudaSlice,
    CudaStream,
};
use clumsy_kernels::{
    Module,
    Modules,
};
use clumsy_kernels::{
    autotune::{
        ModuleTuning,
        TuningCache,
    },
    gemm::GemmImpl,
};
use std::{
    cell::{
        OnceCell,
        RefCell,
    },
    collections::HashMap,
    rc::Rc,
};

/// Cheaply cloned, thread-local execution owner. Separate constructions
/// remain separate owners even when they select the same GPU ordinal.
#[derive(Clone)]
pub struct CudaDevice(Rc<CudaState>);
struct CudaState {
    modules: RefCell<Modules<clumsy_gpu_driver::Cuda>>,
    layout_axes: RefCell<HashMap<Box<[u64]>, CudaSlice<u64>>>,
    binary_tuning: super::binary::BinaryTuning,
    gemm_tuning: OnceCell<Rc<RefCell<TuningCache<GemmImpl>>>>,
    #[cfg(feature = "ggml")]
    packed_tuning: OnceCell<Rc<RefCell<TuningCache<clumsy_kernels::ggml::PackedRecipe>>>>,
    staging: super::staging::Staging<clumsy_gpu_driver::Cuda>,
    #[cfg(feature = "cublaslt")]
    cublaslt: RefCell<Option<clumsy_gpu_driver::cublaslt::Handle>>,
    stream: Rc<CudaStream>,
    context: Rc<CudaContext>,
}
impl CudaDevice {
    /// Enumerate driver ordinals and names without creating contexts, streams
    /// or loading the embedded kernel artifact.
    pub fn list() -> Result<Vec<super::DeviceInfo>> {
        Ok(CudaContext::list()?
            .into_iter()
            .map(|info| info.map_selector(super::DeviceSelector::Cuda))
            .collect())
    }
    /// Load one selected module now, using the ordinary launch cache.
    pub fn preload(&self, module: &Module) -> Result<()> {
        self.0.modules.borrow_mut().preload(module)
    }
    /// Load through the ordinary cache and inspect its retained executable image.
    /// The callback must not re-enter this owner's kernel cache. DriverPtx exposes
    /// the JIT input, not driver-generated machine code.
    pub fn inspect_image<R>(
        &self,
        module: &Module,
        inspect: impl FnOnce(clumsy_kernels::cuda::ModuleSource, &[u8]) -> R,
    ) -> Result<R> {
        self.0.modules.borrow_mut().inspect_image(module, inspect)
    }
    /// Open without eagerly loading modules, reading `CLUMSY_GPU_COMPLETION` once.
    pub fn new(ordinal: usize) -> Result<Self> {
        Self::with_options(ordinal, DeviceOptions::from_env()?)
    }
    /// Open with immutable completion options, bypassing `CLUMSY_GPU_COMPLETION`.
    pub fn with_options(ordinal: usize, options: DeviceOptions) -> Result<Self> {
        let (context, stream) = Self::open(ordinal, options)?;
        Ok(Self::own(Modules::lazy(context.clone())?, stream, context))
    }
    /// Open with prebuilt images (`Image::from_directory`) used ahead of
    /// compilation for their exact SM. See `Modules::with_images`.
    /// Reads `CLUMSY_GPU_COMPLETION` once during construction.
    pub fn with_images(ordinal: usize, images: Vec<clumsy_kernels::Image>) -> Result<Self> {
        Self::with_images_and_options(ordinal, images, DeviceOptions::from_env()?)
    }
    /// Use prebuilt images and immutable options, bypassing `CLUMSY_GPU_COMPLETION`.
    pub fn with_images_and_options(
        ordinal: usize,
        images: Vec<clumsy_kernels::Image>,
        options: DeviceOptions,
    ) -> Result<Self> {
        let (context, stream) = Self::open(ordinal, options)?;
        Ok(Self::own(
            Modules::with_images(context.clone(), images)?,
            stream,
            context,
        ))
    }
    fn open(ordinal: usize, options: DeviceOptions) -> Result<(Rc<CudaContext>, Rc<CudaStream>)> {
        anyhow::ensure!(ordinal <= i32::MAX as usize, "CUDA device ordinal is out of range");
        let context =
            CudaContext::with_options(ordinal, options).with_context(|| format!("create CUDA device {ordinal}"))?;
        let stream = context.new_stream().context("create CUDA execution stream")?;
        Ok((context, stream))
    }
    fn own(modules: Modules<clumsy_gpu_driver::Cuda>, stream: Rc<CudaStream>, context: Rc<CudaContext>) -> Self {
        Self(Rc::new(CudaState {
            #[cfg(feature = "cublaslt")]
            cublaslt: RefCell::new(None),
            modules: RefCell::new(modules),
            layout_axes: RefCell::default(),
            binary_tuning: super::binary::BinaryTuning::default(),
            gemm_tuning: OnceCell::new(),
            #[cfg(feature = "ggml")]
            packed_tuning: OnceCell::new(),
            staging: super::staging::Staging::new(stream.clone()),
            stream,
            context,
        }))
    }
    pub(crate) fn staging_slot(
        &self,
        bytes: usize,
    ) -> Result<Option<clumsy_gpu_driver::HostSlot<clumsy_gpu_driver::Cuda>>> {
        self.0.staging.try_acquire(bytes)
    }
    /// Dimensions and strides are immutable. Reuse exact small layouts
    /// on this stream, but let graph recording/capture own its upload sequence.
    pub(crate) fn layout_axes(&self, axes: &[u64]) -> Result<CudaSlice<u64>> {
        let stream = self.stream();
        if axes.len() > 12 || stream.has_capture_frame() || stream.is_capturing()? {
            return Ok(stream.clone_htod(axes)?);
        }
        let mut cache = self.0.layout_axes.borrow_mut();
        if let Some(buffer) = cache.get(axes) {
            return Ok(buffer.clone());
        }
        let buffer = stream.clone_htod(axes)?;
        if cache.len() >= 256 {
            // Layouts are immutable; any one can be evicted and uploaded again.
            cache.extract_if(|_, _| true).next();
        }
        cache.insert(axes.into(), buffer.clone());
        Ok(buffer)
    }
    /// Submit one typed entry of any module, catalogue or `Module::new`, on this
    /// device's stream, ordered with every tensor operation. The decision is the
    /// one submitted. See `clumsy_kernels::Modules::<clumsy_gpu_driver::Cuda>::launch`.
    /// # Safety
    /// A matches the entry's device ABI and all pointees, work facts, participation
    /// and scratch requirements satisfy its contract; addresses belong to this
    /// device and stay owned through completion or an ordered free. Keep the
    /// `CudaAllocation` read/write guards alive through this call so the
    /// addresses are ordered on this stream.
    pub unsafe fn launch<A, W>(
        &self,
        module: &Module,
        kernel: &TypedKernel<A, W>,
        args: &A,
        work: &W,
    ) -> Result<LaunchDecision> {
        // SAFETY: the caller upholds this fn's `# Safety` contract, which covers Modules::launch's ABI,
        // pointee, guard and owner-lifetime requirements. The stream was created from the same context
        // as these modules (Self::open/own), and Modules::launch re-checks that with Rc::ptr_eq.
        self.with_module(module, |rt| unsafe { rt.launch(kernel, args, work) })
    }
    /// Inspect the exact entry's launch without submitting it. See `Modules::plan`.
    pub fn plan<A, W>(
        &self,
        module: &Module,
        kernel: &TypedKernel<A, W>,
        args: &A,
        work: &W,
    ) -> Result<LaunchDecision> {
        self.with_module(module, |rt| rt.plan(kernel, args, work))
    }
    /// Raise one entry's dynamic shared-memory limit above the driver default and
    /// return its refreshed resources. See `Modules::set_max_dynamic_shared_bytes`.
    pub fn set_max_dynamic_shared_bytes<A, W>(
        &self,
        module: &Module,
        kernel: &TypedKernel<A, W>,
        bytes: usize,
    ) -> Result<KernelResources> {
        self.0
            .modules
            .borrow_mut()
            .set_max_dynamic_shared_bytes(module, kernel, bytes)
    }
    /// Hardware facts probed during construction. Gpu is owned and 'static;
    /// this borrow needs no mutable access to the loaded-kernel cache.
    pub fn gpu(&self) -> &Gpu {
        self.0.context.gpu()
    }
    pub fn ordinal(&self) -> usize {
        self.0.context.ordinal()
    }
    /// Immutable options shared by this owner's streams, events and clones.
    pub fn options(&self) -> DeviceOptions {
        self.0.context.options()
    }
    pub fn completion_mode(&self) -> CompletionMode {
        self.0.context.completion_mode()
    }
    pub fn same_device(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
    pub async fn synchronize(&self) -> Result<()> {
        self.0.stream.completion()?.await.context("synchronize CUDA execution")
    }
    pub fn context(&self) -> &Rc<CudaContext> {
        &self.0.context
    }
    /// Raw allocation read/write guards describe work enqueued on this stream.
    pub fn stream(&self) -> &Rc<CudaStream> {
        &self.0.stream
    }
    pub(crate) fn modules(&self) -> &RefCell<Modules<clumsy_gpu_driver::Cuda>> {
        &self.0.modules
    }
    /// Resolve the module and access its typed tuning records on this thread.
    pub fn module_tuning(&self, module: &Module) -> Result<ModuleTuning> {
        self.modules().borrow_mut().module_tuning(module)
    }
    /// Bind one module to this device's stream for the closure. Use the runtime,
    /// not a second borrow of the device's module registry, inside the closure.
    pub fn with_module<R>(&self, module: &Module, f: impl FnOnce(&mut ModuleRuntime<'_>) -> Result<R>) -> Result<R> {
        let mut modules = self.modules().try_borrow_mut()?;
        f(&mut ModuleRuntime::cuda(module, &mut modules, self.stream()))
    }
    /// Select a legal binary schedule while preserving the current scalar operation.
    /// # Safety
    /// Current input/output and metadata guards must span every repeated enqueue.
    /// Work and traversal describe these exact operands and the output is disjoint.
    pub(crate) unsafe fn binary_map<T, R, Op>(
        &self,
        args: &clumsy_kernels::binary::arguments::BinaryArgs<T, Op::Output, Op, R>,
        work: &clumsy_compute::raw_tensor::MapWork,
        traversal: clumsy_kernels::binary::Traversal<'_>,
    ) -> Result<clumsy_kernels::binary::BinaryRecipe>
    where
        T: crate::TensorElement,
        R: crate::TensorElement,
        Op: clumsy_kernels::binary::arguments::BinaryKernel<T, R> + clumsy_compute::ops::OperationConfig + 'static,
        Op::Output: crate::TensorElement,
    {
        use clumsy_kernels::{
            BINARY,
            binary::BinaryRecipe,
            binary_tuning::{
                BinaryImpl,
                BinaryInvocation,
            },
        };
        let level = match crate::tuning::requested_policy() {
            crate::TuningPolicy::Bypass => {
                let kernel = args.kernel_with_work(work)?;
                // SAFETY: the caller guards this ordinary invocation. Bypass
                // constructs no tuning key, owner slots, cache or timer.
                self.with_module(&BINARY, |rt| unsafe { rt.launch(&kernel, args, work).map(|_| ()) })?;
                return Ok(BinaryRecipe::Heuristic);
            }
            crate::TuningPolicy::Enabled(level) => level,
        };
        let invocation = BinaryInvocation::new(*args, *work, traversal)?;
        let cache = self
            .0
            .binary_tuning
            .cache::<BinaryImpl<T, Op, R>>(Op::TUNING_SLOT, || self.module_tuning(&BINARY))?;
        // SAFETY: each admitted recipe prepares the same immutable inputs and
        // disjoint output, with current metadata/resources and retained entries.
        self.with_module(&BINARY, |rt| unsafe {
            crate::tuning::execute(crate::tuning::ProfileFamily::Binary, rt, cache, &invocation, level)
        })
        .map(|choice| choice.recipe())
    }
    pub(crate) unsafe fn gemm_f32(
        &self,
        args: &clumsy_kernels::nn::arguments::WideMatmulArgs<f32>,
    ) -> Result<GemmImpl> {
        let level = match crate::tuning::requested_policy() {
            crate::TuningPolicy::Bypass => {
                // SAFETY: the caller guards the current inputs and disjoint
                // output; the heuristic prepares and runs one valid NN choice.
                return self.with_module(&clumsy_kernels::NN, |rt| unsafe {
                    clumsy_kernels::autotune::execute_heuristic::<GemmImpl>(rt, args)
                });
            }
            crate::TuningPolicy::Enabled(level) => level,
        };
        // Resolve the logical NN/family bucket before borrowing the module
        // runtime. Failed initialization leaves the cell available for retry.
        let cache = match self.0.gemm_tuning.get() {
            Some(cache) => cache,
            None => {
                let cache = self.module_tuning(&clumsy_kernels::NN)?.cache::<GemmImpl>();
                self.0.gemm_tuning.get_or_init(|| cache)
            }
        };
        // SAFETY: the caller guards both inputs and the disjoint output on this stream;
        // all eligible NN candidates compute the same nonbatched F32 product.
        self.with_module(&clumsy_kernels::NN, |rt| unsafe {
            crate::tuning::execute(crate::tuning::ProfileFamily::GemmF32, rt, cache, args, level)
        })
    }
    /// Submit an eligible packed GGML recipe, or leave the product to the caller.
    /// # Safety
    /// The caller guards the current initialized inputs, batch metadata and
    /// disjoint output on this owner's stream through every stage enqueue.
    /// A shared pack is bound to one unchanged, unbatched BF16 input row
    /// for the duration of this forward on this stream.
    #[cfg(feature = "ggml")]
    pub(crate) unsafe fn packed_ggml<T: clumsy_compute::Scalar>(
        &self,
        format: clumsy_compute::encoding::QuantizedFormat,
        reconstruction: clumsy_compute::DType,
        args: &clumsy_compute::nn::quantized::QuantizedMatmulArgs<T>,
        host_axes: &[u64],
        vector: Option<Rc<clumsy_kernels::packed_ggml::VectorPack>>,
    ) -> Result<Option<clumsy_kernels::ggml::PackedRecipe>> {
        use clumsy_kernels::{
            GGML,
            autotune::NoApplicableCandidate,
            ggml::PackedRecipe,
            packed_ggml::{
                PackedInvocation,
                execute_bypassed,
            },
        };
        let level = match crate::tuning::requested_policy() {
            crate::TuningPolicy::Bypass => {
                // SAFETY: the caller retains current resources for the complete
                // heuristic. No tuning request or owner bucket is constructed.
                return self.with_module(&GGML, |runtime| unsafe {
                    execute_bypassed(runtime, format, reconstruction, args, host_axes, vector.as_ref())
                });
            }
            crate::TuningPolicy::Enabled(level) => level,
        };
        let Some(mut invocation) = self.with_module(&GGML, |runtime| {
            PackedInvocation::new(runtime, format, reconstruction, args, host_axes)
        })?
        else {
            return Ok(None);
        };
        if level == crate::TuningLevel::Heuristic
            && let Some(vector) = vector
        {
            // SAFETY: the caller guards the same activation for the entire group.
            unsafe { invocation.share_vector(vector) };
        }
        let cache = match self.0.packed_tuning.get() {
            Some(cache) => cache,
            None => {
                let cache = self.module_tuning(&GGML)?.cache::<PackedRecipe>();
                self.0.packed_tuning.get_or_init(|| cache)
            }
        };
        // SAFETY: every recipe prepares the same guarded invocation; timed
        // candidates always have private scratch in this GGML namespace.
        let selected = self.with_module(&GGML, |runtime| unsafe {
            crate::tuning::execute_packed(runtime, cache, &invocation, level)
        });
        match selected {
            Ok(recipe) => Ok(Some(recipe)),
            Err(error) if error.is::<NoApplicableCandidate>() => Ok(None),
            Err(error) => Err(error),
        }
    }
    #[cfg(feature = "cublaslt")]
    pub(crate) fn prepare_cublaslt(&self) -> Result<()> {
        let mut owner = self.0.cublaslt.borrow_mut();
        if owner.is_none() {
            *owner = Some(clumsy_gpu_driver::cublaslt::Handle::new(self.0.stream.clone())?);
        }
        Ok(())
    }
    /// Vendor work successfully enqueued on this device's stream and its plan cache.
    #[cfg(feature = "cublaslt")]
    pub fn vendor_gemm_stats(&self) -> clumsy_gpu_driver::blaslt::Stats {
        self.0
            .cublaslt
            .borrow()
            .as_ref()
            .map_or_else(Default::default, |handle| handle.stats())
    }
    #[cfg(feature = "cublaslt")]
    pub(crate) unsafe fn gemm_vendor<T: clumsy_compute::Scalar>(
        &self,
        args: &clumsy_kernels::nn::arguments::WideMatmulArgs<T>,
        metadata: &[u64],
        operation: crate::Gemm,
    ) -> Result<bool> {
        if args.len == 0 || args.k == 0 {
            return Ok(false);
        }
        self.prepare_cublaslt()?;
        let mut owner = self.0.cublaslt.borrow_mut();
        let handle = owner.as_mut().unwrap();
        // SAFETY: the callers (nn.rs execute, nn/dense.rs) bind args to read-guarded same-device inputs
        // and a fresh, disjoint output, passing metadata = prepared.metadata(); batches derives each
        // Matmul from them, the handle runs on this device's stream.
        unsafe { super::vendor::batches(args, metadata, operation, |product| Ok(handle.matmul(product)?)) }
    }
    #[cfg(feature = "cublaslt")]
    pub(crate) unsafe fn gemm_vendor_bias(
        &self,
        args: &clumsy_kernels::nn::arguments::WideMatmulArgs<crate::BF16>,
        bias: *const crate::BF16,
        metadata: &[u64],
    ) -> Result<bool> {
        if args.len == 0 || args.k == 0 {
            return Ok(false);
        }
        self.prepare_cublaslt()?;
        let mut owner = self.0.cublaslt.borrow_mut();
        let handle = owner.as_mut().unwrap();
        // SAFETY: the caller binds read-guarded same-device matrices and packed
        // BF16 bias with a fresh disjoint output. Batches preserves those extents
        // and all enqueues use this owner's stream while the guards remain live.
        unsafe {
            super::vendor::batches(args, metadata, crate::Gemm::default(), |product| {
                Ok(handle.matmul_bias(&clumsy_gpu_driver::blaslt::BiasedMatmul {
                    product: *product,
                    bias: bias.cast(),
                })?)
            })
        }
    }
    #[cfg(feature = "cublaslt")]
    pub(crate) unsafe fn gemm_vendor_fp8<T: clumsy_compute::Scalar>(
        &self,
        args: &clumsy_kernels::nn::fp8::Fp8MatmulArgs<T>,
        metadata: &[u64],
        format: crate::QuantizedFormat,
    ) -> Result<bool> {
        if args.len == 0 || args.k == 0 {
            return Ok(false);
        }
        self.prepare_cublaslt()?;
        let mut owner = self.0.cublaslt.borrow_mut();
        let handle = owner.as_mut().unwrap();
        // SAFETY: the caller (nn/fp8.rs execute) builds args with Fp8MatmulArgs::new_encoded over
        // read-guarded same-device encoded inputs and a fresh output; scales point at those inputs'
        // headers (matmul_scaled_fp8 rejects null/misaligned ones), and the handle uses this stream.
        unsafe { super::vendor::fp8_batches(args, metadata, format, |product| Ok(handle.matmul_scaled_fp8(product)?)) }
    }
}
impl core::fmt::Debug for CudaDevice {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CudaDevice")
            .field("ordinal", &self.ordinal())
            .field("completion", &self.completion_mode())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Device,
        DeviceRef,
        Tensor,
    };

    #[cfg(feature = "cublaslt")]
    #[clumsy_compute_macros::test]
    #[ignore = "requires CUDA and cuBLASLt; run explicitly with --ignored"]
    async fn cublaslt_projection_and_grouped_attention_route() -> Result<()> {
        let cuda = CudaDevice::new(0)?;
        let device = Device::Cuda(cuda.clone());
        assert!(cuda.0.cublaslt.borrow().is_none());
        let values = |len: usize| (0..len).map(|i| (i % 13) as f32 - 6.).collect::<Vec<_>>();
        let weights = Tensor::from_slice(&values(5 * 4), &[5, 4])?.permute(&[1, 0])?;
        for m in [1, 3] {
            let input = Tensor::from_slice(&values(m * 4), &[m, 4])?;
            let expected = input.matmul(&weights, None).await?;
            let actual = input
                .to_device(&device)
                .await?
                .matmul(&weights.to_device(&device).await?, None)
                .await?
                .to_device(&Device::Cpu)
                .await?;
            assert_eq!(actual.as_slice::<f32>()?, expected.as_slice::<f32>()?);
        }
        assert!(cuda.0.cublaslt.borrow().is_some());
        // Q rows and KV rows are pitched across heads. KV repeats within each
        // group, but must advance at head/batch boundaries.
        let q = Tensor::from_slice(&values(2 * 2 * 2 * 3 * 4), &[2, 2, 2, 3, 4])?.permute(&[0, 2, 3, 1, 4])?;
        let kv = Tensor::from_slice(&values(2 * 3 * 2 * 4), &[2, 3, 2, 4])?;
        let k = kv.view(crate::DynLayout::strided(&[2, 2, 1, 4, 3], &[24, 4, 0, 1, 8])?, 0)?;
        let v = kv.view(crate::DynLayout::strided(&[2, 2, 1, 3, 4], &[24, 4, 0, 8, 1])?, 0)?;
        let expected_scores = q.matmul(&k, None).await?;
        let expected = expected_scores.matmul(&v, None).await?;
        let scores = q
            .to_device(&device)
            .await?
            .matmul(&k.to_device(&device).await?, None)
            .await?;
        assert_eq!(
            scores.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
            expected_scores.as_slice::<f32>()?
        );
        let actual = scores
            .matmul(&v.to_device(&device).await?, None)
            .await?
            .to_device(&Device::Cpu)
            .await?;
        assert_eq!(actual.as_slice::<f32>()?, expected.as_slice::<f32>()?);
        assert!(cuda.0.cublaslt.borrow().is_some());
        assert!(
            cuda.vendor_gemm_stats().executions >= 4,
            "projection and grouped-attention products must execute via cuBLASLt"
        );
        println!("CUBLASLT_ROUTE_PASS library=true projections=true grouped_attention=true");
        Ok(())
    }

    #[clumsy_compute_macros::test]
    #[ignore = "requires a CUDA device; run explicitly with --ignored"]
    async fn borrowed_tensor_device_does_not_clone_the_execution_owner() {
        let device = CudaDevice::new(0).unwrap();
        let owner = Device::Cuda(device.clone());
        let tensor = Tensor::from_slice_on(&[1f32, 2., 3.], &[3], &owner).await.unwrap();
        let count = Rc::strong_count(&device.0);
        for _ in 0..32 {
            let from_tensor = tensor.device();
            let from_storage = tensor.storage().device();
            assert_eq!(from_tensor, from_storage);
            assert!(from_tensor.same_device(&owner.as_ref()));
            let (DeviceRef::Cuda(a), DeviceRef::Cuda(b)) = (from_tensor, from_storage) else {
                panic!("expected CUDA");
            };
            assert!(core::ptr::eq(a, b));
            assert_eq!(Rc::strong_count(&device.0), count);
        }
        let borrowed = tensor.device();
        let retained = borrowed.to_owned();
        assert!(borrowed.same_device(&retained.as_ref()));
        assert_eq!(Rc::strong_count(&device.0), count + 1);
        let again = borrowed.to_owned();
        assert!(again.same_device(&retained));
        assert_eq!(Rc::strong_count(&device.0), count + 2);
        drop(again);
        assert_eq!(Rc::strong_count(&device.0), count + 1);
        drop(retained);
        assert_eq!(Rc::strong_count(&device.0), count);
        clumsy_runtime::block_on(tensor.device().synchronize()).unwrap();
        assert_eq!(Rc::strong_count(&device.0), count);
    }
}
