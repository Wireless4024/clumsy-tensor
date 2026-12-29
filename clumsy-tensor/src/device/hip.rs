//! One HIP execution stream and its context-local loaded-kernel cache.
use crate::Result;
use anyhow::Context;
use clumsy_compute::{
    TypedKernel,
    launch::{
        Gpu,
        LaunchDecision,
    },
};
use clumsy_gpu_driver::{
    CompletionMode,
    DeviceOptions,
};
use clumsy_kernels::hip::{
    HipContext,
    HipStream,
};
use clumsy_kernels::{
    Module,
    Modules,
};
use clumsy_kernels::{
    ModuleRuntime,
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
    rc::Rc,
};

/// Cheaply cloned, thread-local execution owner. Separate constructions
/// remain separate owners even when they select the same GPU ordinal.
#[derive(Clone)]
pub struct HipDevice(Rc<HipState>);
struct HipState {
    modules: RefCell<Modules<clumsy_gpu_driver::Hip>>,
    binary_tuning: super::binary::BinaryTuning,
    gemm_tuning: OnceCell<Rc<RefCell<TuningCache<GemmImpl>>>>,
    #[cfg(feature = "ggml")]
    packed_tuning: OnceCell<Rc<RefCell<TuningCache<clumsy_kernels::ggml::PackedRecipe>>>>,
    staging: super::staging::Staging<clumsy_gpu_driver::Hip>,
    #[cfg(feature = "hipblaslt")]
    hipblaslt: RefCell<Option<clumsy_gpu_driver::hipblaslt::Handle>>,
    stream: Rc<HipStream>,
    context: Rc<HipContext>,
}
impl HipDevice {
    /// Enumerate driver ordinals and names without creating contexts, streams
    /// or loading the embedded kernel artifact.
    pub fn list() -> Result<Vec<super::DeviceInfo>> {
        Ok(HipContext::list()?
            .into_iter()
            .map(|info| info.map_selector(super::DeviceSelector::Hip))
            .collect())
    }
    /// Load one selected module now, using the ordinary launch cache.
    pub fn preload(&self, module: &Module) -> Result<()> {
        self.0.modules.borrow_mut().preload(module)
    }
    /// Inspect the exact code object retained by this owner's module cache.
    pub fn inspect_image<R>(&self, module: &Module, inspect: impl FnOnce(&[u8]) -> R) -> Result<R> {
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
    /// Open with prebuilt code objects (`Image::from_directory`) used
    /// ahead of embedded ones for their exact processor. See `Modules::with_images`.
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
    fn open(ordinal: usize, options: DeviceOptions) -> Result<(Rc<HipContext>, Rc<HipStream>)> {
        anyhow::ensure!(ordinal <= i32::MAX as usize, "HIP device ordinal is out of range");
        // The shared HIP owner retains hipMalloc/hipFree until requalification; see docs/src/backends/hip.md.
        let context =
            HipContext::with_options(ordinal, options).with_context(|| format!("create HIP device {ordinal}"))?;
        let stream = context.new_stream().context("create HIP execution stream")?;
        Ok((context, stream))
    }
    fn own(modules: Modules<clumsy_gpu_driver::Hip>, stream: Rc<HipStream>, context: Rc<HipContext>) -> Self {
        Self(Rc::new(HipState {
            #[cfg(feature = "hipblaslt")]
            hipblaslt: RefCell::new(None),
            modules: RefCell::new(modules),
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
    ) -> Result<Option<clumsy_gpu_driver::HostSlot<clumsy_gpu_driver::Hip>>> {
        self.0.staging.try_acquire(bytes)
    }
    /// Submit one typed entry of any module with a code object for this GPU on
    /// this device's stream, ordered with every tensor operation. The decision is
    /// the one submitted. See `clumsy_kernels::Modules::<clumsy_gpu_driver::Hip>::launch`.
    /// # Safety
    /// A matches the entry's device ABI and all pointees, work facts, participation
    /// and scratch requirements satisfy its contract; addresses belong to this
    /// device and stay owned through completion or an ordered free. Keep the
    /// `HipAllocation` read/write guards alive through this call so the addresses
    /// are ordered on this stream.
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
    /// The shared HIP owner completes borrowed uploads before returning.
    pub(crate) fn upload<T: clumsy_compute::memory::MemoryValue>(
        &self,
        values: &[T],
    ) -> Result<clumsy_kernels::hip::HipSlice<T>> {
        self.stream().clone_htod(values).context("upload HIP bytes or metadata")
    }
    /// Hardware facts probed during construction. Gpu is owned and 'static;
    /// this borrow needs no mutable access to the loaded-kernel cache.
    pub fn gpu(&self) -> &Gpu {
        self.0.context.gpu()
    }
    /// Launch facts including the selected module's compiled wave width.
    pub fn module_gpu(&self, module: &Module) -> Result<Gpu> {
        self.0.modules.borrow_mut().module_gpu(module)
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
        self.0.stream.completion()?.await.context("synchronize HIP execution")
    }
    pub fn context(&self) -> &Rc<HipContext> {
        &self.0.context
    }
    /// Raw allocation read/write guards describe work enqueued on this stream.
    pub fn stream(&self) -> &Rc<HipStream> {
        &self.0.stream
    }
    pub(crate) fn modules(&self) -> &RefCell<Modules<clumsy_gpu_driver::Hip>> {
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
        f(&mut ModuleRuntime::hip(module, &mut modules, self.stream()))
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
    #[cfg(feature = "hipblaslt")]
    pub(crate) fn prepare_hipblaslt(&self) -> Result<()> {
        let mut owner = self.0.hipblaslt.borrow_mut();
        if owner.is_none() {
            *owner = Some(clumsy_gpu_driver::hipblaslt::Handle::new(self.0.stream.clone())?);
        }
        Ok(())
    }
    /// Vendor work successfully enqueued on this device's stream and its plan cache.
    #[cfg(feature = "hipblaslt")]
    pub fn vendor_gemm_stats(&self) -> clumsy_gpu_driver::blaslt::Stats {
        self.0
            .hipblaslt
            .borrow()
            .as_ref()
            .map_or_else(Default::default, |handle| handle.stats())
    }
    #[cfg(feature = "hipblaslt")]
    pub(crate) unsafe fn gemm_vendor<T: clumsy_compute::Scalar>(
        &self,
        args: &clumsy_kernels::nn::arguments::WideMatmulArgs<T>,
        metadata: &[u64],
        operation: crate::Gemm,
    ) -> Result<bool> {
        if args.len == 0 || args.k == 0 {
            return Ok(false);
        }
        self.prepare_hipblaslt()?;
        let mut owner = self.0.hipblaslt.borrow_mut();
        let handle = owner.as_mut().unwrap();
        // SAFETY: the callers (nn.rs execute, nn/dense.rs) bind args to read-guarded same-device inputs
        // and a fresh, disjoint output, passing metadata = prepared.metadata(); batches derives each
        // Matmul from them and the handle runs on this device's stream.
        unsafe { super::vendor::batches(args, metadata, operation, |product| Ok(handle.matmul(product)?)) }
    }
    #[cfg(feature = "hipblaslt")]
    pub(crate) unsafe fn gemm_vendor_fp8<T: clumsy_compute::Scalar>(
        &self,
        args: &clumsy_kernels::nn::fp8::Fp8MatmulArgs<T>,
        metadata: &[u64],
        format: crate::QuantizedFormat,
    ) -> Result<bool> {
        if args.len == 0 || args.k == 0 {
            return Ok(false);
        }
        self.prepare_hipblaslt()?;
        let mut owner = self.0.hipblaslt.borrow_mut();
        let handle = owner.as_mut().unwrap();
        // SAFETY: the caller (nn/fp8.rs execute) builds args with Fp8MatmulArgs::new_encoded over
        // read-guarded same-device encoded inputs and a fresh output; scales point at those inputs'
        // headers (matmul_scaled_fp8 rejects null/misaligned ones), and the handle uses this stream.
        unsafe { super::vendor::fp8_batches(args, metadata, format, |product| Ok(handle.matmul_scaled_fp8(product)?)) }
    }
}
impl core::fmt::Debug for HipDevice {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HipDevice")
            .field("ordinal", &self.ordinal())
            .field("completion", &self.completion_mode())
            .finish_non_exhaustive()
    }
}
