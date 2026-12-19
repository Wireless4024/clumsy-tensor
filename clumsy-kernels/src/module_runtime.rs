//! Borrowed execution on one GPU stream using one module. Resolution returns
//! typed, owner-bound entries; repeated submission retains their executable and
//! reads current resources without consulting the catalogue or entry-name cache.
use crate::{
    Module,
    autotune::{
        AutotunableImpl,
        NativeMeasurement,
        TuningCache,
        TuningOptions,
        profile::{
            AxisProfile,
            ProfileOutcome,
            ProfilePoint,
        },
    },
};
use anyhow::Result;
use clumsy_compute::{
    TypedKernel,
    launch::{
        Gpu,
        LaunchDecision,
        LaunchError,
    },
};
use std::{
    cell::RefCell,
    rc::Rc,
};

/// A validated native entry retained by a prepared invocation. Each concrete
/// handle owns its executable lifetime and is accepted only by its resolving
/// owner. The launch policy still receives the current arguments and work.
pub enum ResolvedKernel<A, W = ()> {
    #[cfg(feature = "cuda")]
    Cuda(crate::Entry<clumsy_gpu_driver::Cuda, A, W>),
    #[cfg(feature = "hip")]
    Hip(crate::Entry<clumsy_gpu_driver::Hip, A, W>),
}

impl<A, W> ResolvedKernel<A, W> {
    pub fn name(&self) -> &'static str {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(entry) => entry.name(),
            #[cfg(feature = "hip")]
            Self::Hip(entry) => entry.name(),
        }
    }
}

/// A candidate's availability on the selected image and device. Fatal failures
/// remain the surrounding `Result`'s error. An eligible empty launch stays
/// eligible; the family decides whether its stage requires nonempty work.
#[derive(Debug)]
pub enum Probe<T> {
    Eligible(T),
    Ineligible(Ineligibility),
}

/// Why the selected candidate cannot run here.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IneligibilityReason {
    MissingEntry,
    InvalidGeometry,
}

/// A typed rejection with the original module, entry and native error context.
#[derive(Debug)]
pub struct Ineligibility {
    reason: IneligibilityReason,
    error: anyhow::Error,
}
impl Ineligibility {
    pub fn reason(&self) -> IneligibilityReason {
        self.reason
    }
    pub fn error(&self) -> &anyhow::Error {
        &self.error
    }
}

impl<T> Probe<T> {
    // Only a loader's absence marker or a device/function geometry failure
    // rejects the candidate. Any other failure is fatal.
    pub(crate) fn from_result(result: Result<T>) -> Result<Self> {
        match result {
            Ok(value) => Ok(Self::Eligible(value)),
            Err(error) => {
                let reason = match error.downcast_ref::<crate::SymbolError>() {
                    Some(crate::SymbolError::Missing { .. }) => Some(IneligibilityReason::MissingEntry),
                    _ => match error.downcast_ref::<LaunchError>() {
                        Some(LaunchError::InvalidGeometry(_)) => Some(IneligibilityReason::InvalidGeometry),
                        _ => None,
                    },
                };
                match reason {
                    Some(reason) => Ok(Self::Ineligible(Ineligibility { reason, error })),
                    None => Err(error),
                }
            }
        }
    }
}

pub struct ModuleRuntime<'a> {
    module: &'a Module,
    backend: Backend<'a>,
}
enum Backend<'a> {
    #[cfg(feature = "cuda")]
    Cuda(
        &'a mut crate::Modules<clumsy_gpu_driver::Cuda>,
        &'a Rc<crate::cuda::CudaStream>,
    ),
    #[cfg(feature = "hip")]
    Hip(
        &'a mut crate::Modules<clumsy_gpu_driver::Hip>,
        &'a Rc<crate::hip::HipStream>,
    ),
}

// Each arm has concrete, matching module and stream types; callers see neither.
macro_rules! dispatch {
    ($runtime:expr, |$modules:pat_param, $stream:pat_param| $body:expr) => {
        match &mut $runtime.backend {
            #[cfg(feature = "cuda")]
            Backend::Cuda($modules, $stream) => $body,
            #[cfg(feature = "hip")]
            Backend::Hip($modules, $stream) => $body,
        }
    };
}

impl<'a> ModuleRuntime<'a> {
    #[cfg(feature = "cuda")]
    pub fn cuda(
        module: &'a Module,
        modules: &'a mut crate::Modules<clumsy_gpu_driver::Cuda>,
        stream: &'a Rc<crate::cuda::CudaStream>,
    ) -> Self {
        Self {
            module,
            backend: Backend::Cuda(modules, stream),
        }
    }
    #[cfg(feature = "hip")]
    pub fn hip(
        module: &'a Module,
        modules: &'a mut crate::Modules<clumsy_gpu_driver::Hip>,
        stream: &'a Rc<crate::hip::HipStream>,
    ) -> Self {
        Self {
            module,
            backend: Backend::Hip(modules, stream),
        }
    }
    pub fn gpu(&self) -> &Gpu {
        match &self.backend {
            #[cfg(feature = "cuda")]
            Backend::Cuda(modules, _) => modules.gpu(),
            #[cfg(feature = "hip")]
            Backend::Hip(modules, _) => modules.gpu(),
        }
    }
    /// Facts for this selected module, including the compiled HIP wave width.
    pub fn module_gpu(&mut self) -> Result<Gpu> {
        match &mut self.backend {
            #[cfg(feature = "cuda")]
            Backend::Cuda(modules, _) => Ok(*modules.gpu()),
            #[cfg(feature = "hip")]
            Backend::Hip(modules, _) => modules.module_gpu(self.module),
        }
    }
    /// A family-owned property cached with this runtime's selected image.
    pub fn image_fact<F: crate::ImageFact>(&mut self) -> Result<&F::Value> {
        dispatch!(self, |modules, _| modules.image_fact::<F>(self.module))
    }
    pub fn plan<A, W>(&mut self, kernel: &TypedKernel<A, W>, args: &A, work: &W) -> Result<LaunchDecision> {
        dispatch!(self, |modules, _| modules.plan(self.module, kernel, args, work))
    }
    /// Resolve the selected image and host signature once for repeated use.
    pub fn resolve<A, W>(&mut self, kernel: &TypedKernel<A, W>) -> Result<ResolvedKernel<A, W>> {
        match &mut self.backend {
            #[cfg(feature = "cuda")]
            Backend::Cuda(modules, _) => modules.resolve(self.module, kernel).map(ResolvedKernel::Cuda),
            #[cfg(feature = "hip")]
            Backend::Hip(modules, _) => modules.resolve(self.module, kernel).map(ResolvedKernel::Hip),
        }
    }
    /// Recompute a launch from current arguments, work and entry resources.
    pub fn plan_resolved<A, W>(&mut self, entry: &ResolvedKernel<A, W>, args: &A, work: &W) -> Result<LaunchDecision> {
        match (&mut self.backend, entry) {
            #[cfg(feature = "cuda")]
            (Backend::Cuda(modules, _), ResolvedKernel::Cuda(entry)) => modules.plan_resolved(entry, args, work),
            #[cfg(feature = "hip")]
            (Backend::Hip(modules, _), ResolvedKernel::Hip(entry)) => modules.plan_resolved(entry, args, work),
            #[cfg(all(feature = "cuda", feature = "hip"))]
            _ => anyhow::bail!("resolved entry and execution backend differ"),
        }
    }
    /// Resolve and plan a candidate without submitting it. An absent optional
    /// entry or incompatible launch geometry yields a typed rejection. Invalid
    /// work, missing policy/image, ABI mismatches and raw driver failures remain
    /// errors. The returned entry retains its executable and owner identity.
    pub fn probe<A, W>(
        &mut self,
        kernel: &TypedKernel<A, W>,
        args: &A,
        work: &W,
    ) -> Result<Probe<(ResolvedKernel<A, W>, LaunchDecision)>> {
        let resolve: Result<_> = (|| {
            let entry = self.resolve(kernel)?;
            let decision = self.plan_resolved(&entry, args, work)?;
            Ok((entry, decision))
        })();
        Probe::from_result(resolve)
    }
    /// Submit the typed entry using the bound module and stream. Returns the submitted decision.
    /// # Safety
    /// The module registry and stream belong to the same owner. The kernel ABI, work facts,
    /// pointees and access guards must satisfy the entry's contract through enqueue;
    /// allocations must live until completion or an ordered free.
    pub unsafe fn launch<A, W>(&mut self, kernel: &TypedKernel<A, W>, args: &A, work: &W) -> Result<LaunchDecision> {
        // SAFETY: the caller supplies the module/stream owner match and this
        // exact entry's argument, work, access-guard and completion contract.
        dispatch!(self, |modules, stream| unsafe {
            modules.launch(self.module, stream, kernel, args, work)
        })
    }
    /// Submit a retained entry using current work and resources, without discovery.
    /// # Safety
    /// The entry, arguments, work, pointees and access guards satisfy `launch`'s
    /// contract. This runtime must use the same execution owner that resolved it.
    pub unsafe fn launch_resolved<A, W>(
        &mut self,
        entry: &ResolvedKernel<A, W>,
        args: &A,
        work: &W,
    ) -> Result<LaunchDecision> {
        match (&mut self.backend, entry) {
            #[cfg(feature = "cuda")]
            (Backend::Cuda(modules, stream), ResolvedKernel::Cuda(entry)) => {
                // SAFETY: the matching variant retains the CUDA executable;
                // the caller preserves this owner's guarded invocation.
                unsafe { modules.launch_resolved(stream, entry, args, work) }
            }
            #[cfg(feature = "hip")]
            (Backend::Hip(modules, stream), ResolvedKernel::Hip(entry)) => {
                // SAFETY: the matching variant retains the HIP executable;
                // the caller preserves this owner's guarded invocation.
                unsafe { modules.launch_resolved(stream, entry, args, work) }
            }
            #[cfg(all(feature = "cuda", feature = "hip"))]
            _ => anyhow::bail!("resolved entry and execution backend differ"),
        }
    }
    /// Use an already enrolled typed bucket with this stream's capture state and
    /// timing events. Retain the bucket returned by `ModuleTuning::cache` across
    /// invocations to avoid module and family discovery on this path.
    /// # Safety
    /// The module and stream satisfy `launch`'s owner contract, and the module and
    /// arguments are valid for every candidate in the operation family `I`. The
    /// bucket belongs to this logical module and compatible executable identity.
    pub unsafe fn execute_tuned<I>(
        &mut self,
        cache: &Rc<RefCell<TuningCache<I>>>,
        args: &I::Args,
        options: TuningOptions<'_, I>,
    ) -> Result<I>
    where
        I: AutotunableImpl<Runtime<'a> = Self> + 'static,
        I::Key: 'static,
    {
        dispatch!(self, |_, stream| {
            let mut measurement = NativeMeasurement::new(Rc::clone(stream));
            // SAFETY: the caller binds this bucket and every candidate to the
            // current invocation; measurement uses this runtime's own stream.
            unsafe { cache.borrow_mut().execute(self, args, options, &mut measurement) }
        })
    }
    /// Execute the ordinary exact-key path and retain its actual provenance for
    /// an enclosing model report. No profile or extra search is constructed.
    /// # Safety
    /// The same owner, argument and cache contracts as [`Self::execute_tuned`]
    /// apply.
    pub unsafe fn execute_observed<I>(
        &mut self,
        cache: &Rc<RefCell<TuningCache<I>>>,
        args: &I::Args,
        options: TuningOptions<'_, I>,
    ) -> Result<ProfileOutcome<I>>
    where
        I: AutotunableImpl<Runtime<'a> = Self> + 'static,
        I::Key: 'static,
    {
        dispatch!(self, |_, stream| {
            let mut measurement = NativeMeasurement::new(Rc::clone(stream));
            // SAFETY: the same guarded invocation and compatible bucket as
            // execute_tuned are used; outcome metadata adds no native access.
            unsafe {
                cache
                    .borrow_mut()
                    .execute_observed(self, args, options, &mut measurement)
            }
        })
    }

    /// Execute with an explicitly declared shape profile in the retained family
    /// bucket. Predictions are prepared for these actual arguments; native
    /// recording/capture suppresses measurement just as for `execute_tuned`.
    /// # Safety
    /// The owner, arguments and guards satisfy the candidate family's native
    /// execution contract. Any cache records are compatible with this logical
    /// module and executable. `point` is the family's projection of these actual
    /// arguments; profile binding and fixed-signature compatibility are checked.
    pub unsafe fn execute_profiled<I, Fixed: Eq, Axis: Eq>(
        &mut self,
        cache: &Rc<RefCell<TuningCache<I>>>,
        args: &I::Args,
        profile: &mut AxisProfile<Fixed, Axis, I>,
        point: &ProfilePoint<Fixed, Axis>,
        options: TuningOptions<'_, I>,
    ) -> Result<ProfileOutcome<I>>
    where
        I: AutotunableImpl<Runtime<'a> = Self> + 'static,
        I::Key: 'static,
    {
        dispatch!(self, |_, stream| {
            let mut measurement = NativeMeasurement::new(Rc::clone(stream));
            // SAFETY: the caller supplies the family's current guarded
            // arguments and matching profile point; timing stays on this stream.
            unsafe {
                cache
                    .borrow_mut()
                    .execute_profiled(self, args, profile, point, options, &mut measurement)
            }
        })
    }
    // Only an out-of-memory result rejects a workspace-dependent candidate.
    pub(crate) fn scratch(&self, bytes: usize) -> Result<Option<Scratch>> {
        let result = match &self.backend {
            #[cfg(feature = "cuda")]
            Backend::Cuda(_, stream) => {
                // SAFETY: private Scratch exposes a guarded device address,
                // never host readback. Prepared stages initialize each region
                // before consuming it on this stream and retain its allocation.
                unsafe { stream.alloc::<u8>(bytes) }.map(Scratch::Cuda)
            }
            #[cfg(feature = "hip")]
            Backend::Hip(_, stream) => {
                // SAFETY: private Scratch has no host readback. Its prepared
                // stages write before reading on this stream, with the buffer
                // owner and device-use guard retained through submission.
                unsafe { stream.alloc::<u8>(bytes) }.map(Scratch::Hip)
            }
        };
        match result {
            Ok(scratch) => Ok(Some(scratch)),
            Err(error) if error.kind() == clumsy_gpu_driver::ErrorKind::OutOfMemory => Ok(None),
            Err(e) => Err(e.into()),
        }
    }
    /// # Safety
    /// `address` is writable for `words` aligned u32s on this stream.
    pub(crate) unsafe fn zero_u32(&mut self, address: u64, words: usize) -> Result<()> {
        // SAFETY: the caller supplies this stream's live, aligned writable
        // extent; memset enqueues exactly the promised number of u32 cells.
        dispatch!(self, |_, stream| unsafe { stream.memset_d32(address, 0, words)? });
        Ok(())
    }
}

pub(crate) enum Scratch {
    #[cfg(feature = "cuda")]
    Cuda(crate::cuda::CudaSlice<u8>),
    #[cfg(feature = "hip")]
    Hip(crate::hip::HipSlice<u8>),
}
impl Scratch {
    pub(crate) fn pointer(&self, runtime: &ModuleRuntime<'_>) -> Result<(u64, clumsy_gpu_driver::UseGuard<'_>)> {
        match (self, &runtime.backend) {
            #[cfg(feature = "cuda")]
            (Self::Cuda(buffer), Backend::Cuda(_, stream)) => Ok(buffer.device_ptr(stream)?),
            #[cfg(feature = "hip")]
            (Self::Hip(buffer), Backend::Hip(_, stream)) => Ok(buffer.device_ptr(stream)?),
            #[cfg(all(feature = "cuda", feature = "hip"))]
            _ => anyhow::bail!("scratch and execution backend differ"),
        }
    }
}

/// A plausible device description for planning tests; nothing is launched.
#[cfg(test)]
pub(crate) fn test_gpu(backend: clumsy_compute::launch::Backend) -> Gpu {
    Gpu {
        backend,
        compute_capability: (8, 9),
        compute_unit_count: 16,
        multiprocessor_count: 16,
        subgroup_size: 32,
        max_work_items_per_workgroup: 1024,
        max_workgroup_size: [1024, 1024, 64],
        max_grid_dim: [65535, 65535, 65535],
        max_work_items_per_multiprocessor: 1536,
        max_workgroups_per_multiprocessor: 24,
        registers_per_workgroup: 65536,
        registers_per_multiprocessor: 65536,
        shared_bytes_per_multiprocessor: 102400,
        shared_bytes_per_workgroup: 49152,
        shared_bytes_per_workgroup_optin: 99328,
        l2_bytes: 1 << 20,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_absent_entry_or_a_geometry_that_does_not_fit_rejects_a_candidate() {
        use crate::SymbolError;
        let (module, name) = ("module", "entry");
        let missing = SymbolError::Missing { module, name };
        let driver = clumsy_gpu_driver::Error::Native {
            api: clumsy_gpu_driver::NativeApi::Driver(clumsy_compute::launch::Backend::Cuda),
            code: 500,
        };
        fn rejection(error: anyhow::Error, expected: IneligibilityReason) -> Ineligibility {
            let Probe::Ineligible(rejection) = Probe::<()>::from_result(Err(error)).unwrap() else {
                panic!("candidate should be ineligible");
            };
            assert_eq!(rejection.reason(), expected);
            rejection
        }
        // The CUDA loader keeps the driver's error as context on a legitimate miss.
        let absent = rejection(
            anyhow::Error::new(missing).context(driver.clone()).context("resolve"),
            IneligibilityReason::MissingEntry,
        );
        assert_eq!(absent.error().downcast_ref::<SymbolError>(), Some(&missing));
        assert_eq!(
            absent
                .error()
                .downcast_ref::<clumsy_gpu_driver::Error>()
                .unwrap()
                .kind(),
            clumsy_gpu_driver::ErrorKind::NotFound
        );
        assert_eq!(std::format!("{}", absent.error()), "resolve");
        let unfit = LaunchError::InvalidGeometry("workgroup exceeds device/function work-item limit");
        let unfit_reason = rejection(
            anyhow::Error::new(unfit).context("plan"),
            IneligibilityReason::InvalidGeometry,
        );
        assert_eq!(unfit_reason.error().downcast_ref::<LaunchError>(), Some(&unfit));
        // A cooperative grid the entry cannot keep resident, under both loaders' contexts.
        let cooperative = clumsy_compute::launch::LaunchConfig {
            workgroup_count: [33, 1, 1],
            workgroup_size: [256, 1, 1],
            dynamic_shared_bytes: 0,
            cooperative: true,
        };
        for per_multiprocessor in [0, 2] {
            let unfit = test_gpu(clumsy_compute::launch::Backend::Cuda)
                .resident_grid(per_multiprocessor, cooperative)
                .unwrap_err();
            rejection(
                anyhow::Error::new(unfit).context("fit").context("plan cooperatively"),
                IneligibilityReason::InvalidGeometry,
            );
        }
        for defect in [
            LaunchError::MissingPolicy,
            LaunchError::InvalidWork("binary work count differs from arguments"),
            LaunchError::ArithmeticOverflow,
        ] {
            let error = Probe::<()>::from_result(Err(anyhow::Error::new(defect).context("plan"))).unwrap_err();
            assert_eq!(error.downcast_ref::<LaunchError>(), Some(&defect));
        }
        assert!(
            Probe::<()>::from_result(Err(anyhow::Error::new(SymbolError::Parameter {
                module,
                name,
                requested_bytes: 16,
                requested_align: 8,
                declared_bytes: 24,
                declared_align: 8,
            })))
            .is_err()
        );
        let raw = Probe::<()>::from_result(Err(anyhow::Error::new(driver).context("resolve"))).unwrap_err();
        assert_eq!(
            raw.downcast_ref::<clumsy_gpu_driver::Error>().unwrap().kind(),
            clumsy_gpu_driver::ErrorKind::NotFound
        );
        let missing_image = Probe::<()>::from_result(Err(anyhow::Error::new(crate::MissingImage(
            module,
            crate::Target::Sm(89),
        ))
        .context("load")))
        .unwrap_err();
        assert!(missing_image.downcast_ref::<crate::MissingImage>().is_some());
        assert!(matches!(
            Probe::from_result(Ok(LaunchDecision::Skip)).unwrap(),
            Probe::Eligible(LaunchDecision::Skip)
        ));
    }

    #[cfg(feature = "cuda")]
    mod cuda {
        use super::*;
        use crate::{
            BackendKey,
            Modules,
            Symbol,
            SymbolError,
            Variant,
            cuda::{
                CudaContext,
                sys,
            },
        };
        use clumsy_compute::{
            Kernel,
            launch::{
                LaunchConfig,
                LaunchContext,
                LaunchPlan,
                PlanResult,
            },
        };
        use std::boxed::Box;

        #[repr(C)]
        struct Args {
            words: [u64; 2],
        }
        const ARGS: Args = Args { words: [0; 2] };
        unsafe extern "C" fn host(_: Args) {}
        fn one_workgroup(size: u32) -> PlanResult {
            Ok(LaunchDecision::Run(LaunchPlan {
                work_items: 1,
                config: LaunchConfig {
                    workgroup_count: [1, 1, 1],
                    workgroup_size: [size, 1, 1],
                    dynamic_shared_bytes: 0,
                    cooperative: false,
                },
            }))
        }
        fn fits(_: &Args, _: &(), _: &LaunchContext<'_>) -> PlanResult {
            one_workgroup(1)
        }
        fn too_wide(_: &Args, _: &(), context: &LaunchContext<'_>) -> PlanResult {
            let gpu = context.gpu;
            one_workgroup(gpu.max_workgroup_size[0] + 1)
        }
        fn wrong_work(_: &Args, _: &(), _: &LaunchContext<'_>) -> PlanResult {
            Err(LaunchError::InvalidWork("the work does not describe these arguments"))
        }
        fn empty(_: &Args, _: &(), _: &LaunchContext<'_>) -> PlanResult {
            Ok(LaunchDecision::Skip)
        }
        type Policy = fn(&Args, &(), &LaunchContext<'_>) -> PlanResult;
        fn kernel(name: &'static str, policy: Option<Policy>) -> TypedKernel<Args> {
            // SAFETY: the host function is erased with its real argument type and
            // the PTX entries below take the same 16-byte aggregate. Nothing is run.
            unsafe {
                TypedKernel::from_raw(
                    Kernel::new(
                        name,
                        core::mem::transmute::<unsafe extern "C" fn(Args), unsafe extern "C" fn()>(host),
                    ),
                    policy,
                )
            }
        }
        fn probe<R>(module: &Module, probe: impl FnOnce(&mut ModuleRuntime<'_>) -> R) -> R {
            let context = CudaContext::new(0).unwrap();
            let stream = context.new_stream().unwrap();
            let mut modules = Modules::lazy(context).unwrap();
            probe(&mut ModuleRuntime::cuda(module, &mut modules, &stream))
        }
        fn table_less() -> Module {
            Module::new("probe").with_variant(Variant::new(BackendKey::CUDA).with_ptx(concat!(
                ".version 7.0\n.target sm_70\n.address_size 64\n",
                ".visible .entry present(.param .align 8 .b8 args[16]) { ret; }\n\0"
            )))
        }

        #[test]
        #[ignore = "requires a CUDA device"]
        fn probe_skips_an_absent_entry_and_a_geometry_that_does_not_fit() {
            probe(&table_less(), |runtime| {
                let resolved = runtime.probe(&kernel("present", Some(fits)), &ARGS, &()).unwrap();
                assert!(matches!(resolved, Probe::Eligible((_, LaunchDecision::Run(_)))));
                let skipped = runtime.probe(&kernel("present", Some(empty)), &ARGS, &()).unwrap();
                assert!(matches!(skipped, Probe::Eligible((_, LaunchDecision::Skip))));
                let Probe::Ineligible(unfit) = runtime.probe(&kernel("present", Some(too_wide)), &ARGS, &()).unwrap()
                else {
                    panic!("oversized workgroup should reject the candidate");
                };
                assert_eq!(unfit.reason(), IneligibilityReason::InvalidGeometry);
                let Probe::Ineligible(absent) = runtime.probe(&kernel("absent", Some(fits)), &ARGS, &()).unwrap()
                else {
                    panic!("missing export should reject the candidate");
                };
                assert_eq!(absent.reason(), IneligibilityReason::MissingEntry);
                assert!(absent.error().downcast_ref::<SymbolError>().is_some());
            });
        }

        #[test]
        #[ignore = "requires a CUDA device"]
        fn probe_reports_a_missing_policy_and_invalid_work() {
            probe(&table_less(), |runtime| {
                let error = runtime
                    .probe(&kernel("present", None), &ARGS, &())
                    .err()
                    .expect("a descriptor without a launch policy");
                assert_eq!(error.downcast_ref(), Some(&LaunchError::MissingPolicy));
                let error = runtime
                    .probe(&kernel("present", Some(wrong_work)), &ARGS, &())
                    .err()
                    .expect("work that does not describe its arguments");
                assert!(matches!(error.downcast_ref(), Some(LaunchError::InvalidWork(_))));
            });
        }

        #[test]
        #[ignore = "requires a CUDA device"]
        fn probe_skips_an_entry_its_table_declares_but_its_image_lacks() {
            let params = Box::leak(Box::new([(0, core::alloc::Layout::new::<Args>())]));
            let symbols = Box::leak(Box::new([Symbol {
                name: "declared",
                parameter_bytes: size_of::<Args>(),
                parameter_align: align_of::<Args>(),
                cuda_params: params,
            }]));
            let module = Module::new("probe_declared").with_variant(
                Variant::new(BackendKey::CUDA)
                    .with_ptx(concat!(
                        ".version 7.0\n.target sm_70\n.address_size 64\n",
                        ".visible .entry other(.param .align 8 .b8 args[16]) { ret; }\n\0"
                    ))
                    .with_symbols(symbols),
            );
            probe(&module, |runtime| {
                let Probe::Ineligible(absent) = runtime.probe(&kernel("declared", Some(fits)), &ARGS, &()).unwrap()
                else {
                    panic!("an entry the image does not export should reject the candidate");
                };
                assert_eq!(absent.reason(), IneligibilityReason::MissingEntry);
                assert_eq!(
                    absent.error().downcast_ref(),
                    Some(&SymbolError::Missing {
                        module: "probe_declared",
                        name: "declared"
                    })
                );
                // The driver's own report stays in the chain.
                #[allow(clippy::unnecessary_cast, reason = "SDK-generated enums can be signed")]
                let not_found = sys::cudaError_enum_CUDA_ERROR_NOT_FOUND as u32;
                assert_eq!(
                    absent
                        .error()
                        .downcast_ref::<clumsy_gpu_driver::Error>()
                        .and_then(|e| e.code()),
                    Some(not_found)
                );
            });
        }
    }
}
