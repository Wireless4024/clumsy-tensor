//! Context-local native image ownership, typed entry binding and submission.
use crate::{
    BackendKey,
    Image,
    ImageFact,
    Module,
    Target,
    Variant,
    catalogue,
    image_fact::ImageFacts,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_compute::{
    KernelAbi,
    TypedKernel,
    launch::{
        Gpu,
        KernelResources,
        LaunchConfig,
        LaunchContext,
        LaunchDecision,
        LaunchPlan,
    },
};
use clumsy_gpu_driver::{
    Device,
    GpuBackend,
    Module as DriverModule,
    Stream,
};
use std::{
    boxed::Box,
    cell::Cell,
    collections::{
        BTreeMap,
        btree_map::Entry as Slot,
    },
    rc::Rc,
    vec::Vec,
};

pub(crate) fn extract_archive(
    bytes: &[u8],
    module: &'static str,
    backend: clumsy_kernels_artifact::Backend,
    target: &Target,
) -> Result<clumsy_kernels_artifact::archive::ExtractedImage> {
    use clumsy_kernels_artifact::archive::{
        ExtractError,
        extract,
    };
    extract(bytes, module, backend, target).map_err(|error| {
        if matches!(error, ExtractError::MissingTarget(_)) {
            anyhow::Error::new(crate::MissingImage(module, target.clone())).context(error)
        } else {
            anyhow::Error::new(error)
        }
    })
}

/// Native image mechanics for the driver's sealed CUDA and HIP backends.
/// The common owner controls caches, supplied-image transactions, entry lifetime
/// and planning. Implementations retain native image and submission contracts.
pub trait NativeLoader: GpuBackend + Sized {
    #[doc(hidden)]
    type State;
    #[doc(hidden)]
    type ImageState;
    #[doc(hidden)]
    type DirectKey: Ord;
    #[doc(hidden)]
    type Prepared;

    #[doc(hidden)]
    fn initialize(context: &Rc<Device<Self>>) -> Result<(Self::State, Target)>;
    #[doc(hidden)]
    fn preload_catalogue(modules: &mut Modules<Self>) -> Result<()>;
    #[doc(hidden)]
    fn direct_key(state: &Self::State, name: &'static str, variant: Option<&Variant>) -> Self::DirectKey;
    #[doc(hidden)]
    fn check_host_abi(abi: KernelAbi) -> Result<()>;
    #[doc(hidden)]
    fn check_submission(_context: &Rc<Device<Self>>) -> Result<()> {
        Ok(())
    }
    #[doc(hidden)]
    fn load(
        context: &Rc<Device<Self>>,
        state: &mut Self::State,
        name: &'static str,
        variant: Option<&Variant>,
        supplied: Option<&mut Image>,
        prepared: Option<Self::Prepared>,
    ) -> Result<Loaded<Self>>;
    #[doc(hidden)]
    fn bind_entry(
        loaded: &mut Loaded<Self>,
        module_name: &'static str,
        variant: Option<&Variant>,
        name: &'static str,
        abi: KernelAbi,
    ) -> Result<Rc<Function<Self>>>;
    #[doc(hidden)]
    fn image_gpu(loaded: &Loaded<Self>) -> Gpu;
    #[doc(hidden)]
    fn read_fact<F: ImageFact>(
        native: &DriverModule<Self>,
        state: &Self::ImageState,
        manifest: &crate::image_fact::ManifestCache,
        module_name: &'static str,
    ) -> Result<F::Value>;
    #[doc(hidden)]
    fn cooperative(
        context: &Rc<Device<Self>>,
        state: &Self::State,
        function: &Function<Self>,
        config: LaunchConfig,
    ) -> Result<LaunchConfig>;
    /// # Safety
    /// The owner/context, validated entry, invocation pointers and launch config
    /// satisfy the native submission contract through enqueue and completion.
    #[doc(hidden)]
    unsafe fn submit<A, W>(
        context: &Rc<Device<Self>>,
        state: &mut Self::State,
        stream: &Rc<Stream<Self>>,
        entry: &Entry<Self, A, W>,
        args: &A,
        config: LaunchConfig,
    ) -> Result<()>;
}

#[doc(hidden)]
pub struct Function<B: NativeLoader> {
    pub(crate) raw: B::RawFunction,
    pub(crate) abi: KernelAbi,
    pub(crate) resources: Cell<KernelResources>,
    pub(crate) image: Rc<DriverModule<B>>,
    pub(crate) gpu: Gpu,
}

/// A validated typed entry bound to one module owner. It retains the selected
/// executable, image GPU facts and current resources, but no invocation pointers.
pub struct Entry<B: NativeLoader, A, W = ()> {
    pub(crate) owner: Rc<()>,
    pub(crate) function: Rc<Function<B>>,
    pub(crate) kernel: TypedKernel<A, W>,
    pub(crate) module_name: &'static str,
}
impl<B: NativeLoader, A, W> Clone for Entry<B, A, W> {
    fn clone(&self) -> Self {
        Self {
            owner: self.owner.clone(),
            function: self.function.clone(),
            kernel: self.kernel,
            module_name: self.module_name,
        }
    }
}
impl<B: NativeLoader, A, W> Entry<B, A, W> {
    pub fn name(&self) -> &'static str {
        self.kernel.name()
    }
}

#[doc(hidden)]
pub struct Loaded<B: NativeLoader> {
    pub(crate) native: Rc<DriverModule<B>>,
    pub(crate) fingerprint: crate::autotune::ImageFingerprint,
    pub(crate) manifest: crate::image_fact::ManifestCache,
    pub(crate) facts: ImageFacts,
    pub(crate) state: B::ImageState,
}

enum Location<K> {
    Catalogue(usize),
    Direct(K),
}

fn cached_slot<'a, T, K: Ord>(
    loaded: &'a mut [Option<T>],
    external: &'a mut BTreeMap<K, T>,
    location: Location<K>,
    load: impl FnOnce() -> Result<T>,
) -> Result<&'a mut T> {
    match location {
        Location::Catalogue(index) => {
            let slot = loaded
                .get_mut(index)
                .context("module index is outside the resolved catalogue")?;
            if slot.is_none() {
                *slot = Some(load()?);
            }
            slot.as_mut().context("catalogue slot is empty")
        }
        Location::Direct(key) => match external.entry(key) {
            Slot::Occupied(entry) => Ok(entry.into_mut()),
            Slot::Vacant(entry) => Ok(entry.insert(load()?)),
        },
    }
}

/// One context-local native owner with sparse logical catalogue slots and a
/// separate cache for direct descriptors. Resolved entries keep images alive
/// after the owner is dropped; final native unload remains driver-owned.
pub struct Modules<B: NativeLoader> {
    pub(crate) owner: Rc<()>,
    pub(crate) context: Rc<Device<B>>,
    pub(crate) target: Target,
    pub(crate) images: Vec<Image>,
    pub(crate) loaded: Box<[Option<Loaded<B>>]>,
    pub(crate) external: BTreeMap<B::DirectKey, Loaded<B>>,
    // Drop backend state after the caches, preserving HIP marker teardown order.
    pub(crate) state: B::State,
}
impl<B: NativeLoader> Modules<B> {
    /// Eagerly prepare applicable catalogue images through the ordinary loader.
    /// CUDA retains compiler-aware preparation; HIP rejects shipped images for
    /// other processors. Unselected families keep empty logical slots.
    pub fn new(context: Rc<Device<B>>) -> Result<Self> {
        let mut modules = Self::lazy(context)?;
        B::preload_catalogue(&mut modules)?;
        Ok(modules)
    }
    /// Every module loads on first use.
    pub fn lazy(context: Rc<Device<B>>) -> Result<Self> {
        Self::with_images(context, Vec::new())
    }
    /// Construct a lazy owner with prebuilt images selected by exact module name
    /// and target before embedded artifacts. Matching duplicates fail at use;
    /// unrelated images remain pending. Failed validation/load retains supplied
    /// storage for retry, and only a successful load consumes it.
    pub fn with_images(context: Rc<Device<B>>, images: Vec<Image>) -> Result<Self> {
        let (state, target) = B::initialize(&context)?;
        let loaded = catalogue::with_catalogue(|catalogue| catalogue.modules().iter().map(|_| None).collect());
        Ok(Self {
            owner: Rc::new(()),
            context,
            state,
            target,
            images,
            loaded,
            external: BTreeMap::new(),
        })
    }
    pub fn gpu(&self) -> &Gpu {
        self.context.gpu()
    }
    /// Launch facts of the selected executable, including its compiled HIP wave.
    pub fn module_gpu(&mut self, module: &Module) -> Result<Gpu> {
        Ok(B::image_gpu(self.slot(module)?))
    }
    /// Read a family-owned property once per loaded image. A failed read is
    /// retried; a cached value does not bind the device or query native state.
    pub fn image_fact<F: ImageFact>(&mut self, module: &Module) -> Result<&F::Value> {
        let Loaded {
            native,
            state,
            manifest,
            facts,
            ..
        } = self.slot(module)?;
        facts.get_or_try_insert::<F>(|| B::read_fact::<F>(native, state, manifest, module.name()))
    }
    pub fn preload(&mut self, module: &Module) -> Result<()> {
        self.slot(module)?;
        Ok(())
    }
    /// Select tuning from actual retained bytes, the requested logical name and
    /// device-wide facts. Image-specific launch wave facts do not rename caches.
    pub fn module_tuning(&mut self, module: &Module) -> Result<crate::autotune::ModuleTuning> {
        let slot = self.slot(module)?;
        Ok(slot
            .fingerprint
            .tuning(*slot.native.device().gpu(), module.name(), slot.native.image()))
    }
    pub(crate) fn slot(&mut self, module: &Module) -> Result<&mut Loaded<B>> {
        catalogue::with_variant(module, BackendKey::from(B::BACKEND), |id, variant| {
            self.slot_at(id.map(|id| id.index()), module.name(), variant, None)
        })
    }
    pub(crate) fn slot_at(
        &mut self,
        index: Option<usize>,
        name: &'static str,
        variant: Option<&Variant>,
        prepared: Option<B::Prepared>,
    ) -> Result<&mut Loaded<B>> {
        let location = match index {
            Some(index) => Location::Catalogue(index),
            None => Location::Direct(B::direct_key(&self.state, name, variant)),
        };
        let Self {
            context,
            state,
            target,
            images,
            loaded,
            external,
            ..
        } = self;
        cached_slot(loaded, external, location, || {
            let selected = Image::select(images, name, target)?;
            let supplied = selected.map(|index| &mut images[index]);
            let loaded = B::load(context, state, name, variant, supplied, prepared)?;
            if let Some(index) = selected {
                images.swap_remove(index);
            }
            Ok(loaded)
        })
    }
    pub(crate) fn function(&mut self, module: &Module, name: &'static str, abi: KernelAbi) -> Result<Rc<Function<B>>> {
        crate::profiling::entry_resolved();
        catalogue::with_variant(module, BackendKey::from(B::BACKEND), |id, variant| {
            B::check_host_abi(abi)?;
            // Image preflight can reject metadata without consuming a pending
            // native error. Cached images still bind before entry lookup.
            let slot = self.slot_at(id.map(|id| id.index()), module.name(), variant, None)?;
            slot.native.device().bind_to_thread()?;
            B::bind_entry(slot, module.name(), variant, name, abi)
        })
    }
    /// Validate this signature once and retain its executable and resource cell.
    pub fn resolve<A, W>(&mut self, module: &Module, kernel: &TypedKernel<A, W>) -> Result<Entry<B, A, W>> {
        let function = self.function(module, kernel.name(), kernel.abi())?;
        Ok(Entry {
            owner: self.owner.clone(),
            function,
            kernel: *kernel,
            module_name: module.name(),
        })
    }
    pub fn resources<A, W>(&mut self, module: &Module, kernel: &TypedKernel<A, W>) -> Result<KernelResources> {
        Ok(self.function(module, kernel.name(), kernel.abi())?.resources.get())
    }
    pub fn plan_resolved<A, W>(&mut self, entry: &Entry<B, A, W>, args: &A, work: &W) -> Result<LaunchDecision> {
        ensure!(
            Rc::ptr_eq(&self.owner, &entry.owner),
            "{} resolved entry owner mismatch",
            B::BACKEND.name()
        );
        entry.function.image.device().bind_to_thread()?;
        self.plan_bound(entry, args, work)
    }
    fn plan_bound<A, W>(&self, entry: &Entry<B, A, W>, args: &A, work: &W) -> Result<LaunchDecision> {
        let function = &entry.function;
        let resources = function.resources.get();
        let context = LaunchContext {
            gpu: &function.gpu,
            function: &resources,
        };
        let decision = entry
            .kernel
            .plan(args, work, &context)
            .with_context(|| std::format!("plan {} {}::{}", B::BACKEND.name(), entry.module_name, entry.name()))?;
        Ok(match decision {
            LaunchDecision::Run(plan) if plan.config.cooperative => LaunchDecision::Run(LaunchPlan {
                config: B::cooperative(&self.context, &self.state, function, plan.config).with_context(|| {
                    std::format!(
                        "plan {} {}::{} cooperatively",
                        B::BACKEND.name(),
                        entry.module_name,
                        entry.name()
                    )
                })?,
                ..plan
            }),
            other => other,
        })
    }
    /// Plan using current work and resources without reading device pointers.
    pub fn plan<A, W>(
        &mut self,
        module: &Module,
        kernel: &TypedKernel<A, W>,
        args: &A,
        work: &W,
    ) -> Result<LaunchDecision> {
        let entry = self.resolve(module, kernel)?;
        self.plan_bound(&entry, args, work)
    }
    /// Submit the typed entry using its current arguments, work and resources.
    /// HIP records a publication marker after an ordinary dispatch; a failure
    /// after enqueue can therefore return an error while the kernel may run.
    /// # Safety
    /// The argument ABI, pointees, prepared work, participation and scratch
    /// requirements satisfy the selected entry. Retain guards through enqueue
    /// and owners through completion. Captured HIP launches omit the ordinary
    /// marker: record a release event immediately after each graph replay.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "clumsy_kernels::Modules::launch"))]
    pub unsafe fn launch<A, W>(
        &mut self,
        module: &Module,
        stream: &Rc<Stream<B>>,
        kernel: &TypedKernel<A, W>,
        args: &A,
        work: &W,
    ) -> Result<LaunchDecision> {
        ensure!(
            Rc::ptr_eq(&self.context, stream.context()),
            "{} module/stream context mismatch",
            B::BACKEND.name()
        );
        B::check_submission(&self.context)?;
        let entry = self.resolve(module, kernel)?;
        // SAFETY: stream identity and resolution establish this owner/context;
        // the caller retains the invocation contract and access guards.
        unsafe { self.launch_bound(stream, &entry, args, work) }
    }
    /// Submit a retained entry without repeating catalogue or symbol discovery.
    /// # Safety
    /// The arguments, pointees, work and guards satisfy [`Self::launch`] for this
    /// entry through enqueue and completion, including HIP replay publication.
    #[cfg_attr(
        feature = "fastrace",
        fastrace::trace(name = "clumsy_kernels::Modules::launch_resolved")
    )]
    pub unsafe fn launch_resolved<A, W>(
        &mut self,
        stream: &Rc<Stream<B>>,
        entry: &Entry<B, A, W>,
        args: &A,
        work: &W,
    ) -> Result<LaunchDecision> {
        ensure!(
            Rc::ptr_eq(&self.owner, &entry.owner),
            "{} resolved entry owner mismatch",
            B::BACKEND.name()
        );
        ensure!(
            Rc::ptr_eq(&self.context, stream.context()),
            "{} module/stream context mismatch",
            B::BACKEND.name()
        );
        B::check_submission(&self.context)?;
        entry.function.image.device().bind_to_thread()?;
        // SAFETY: owner/stream checks and binding establish submission context.
        unsafe { self.launch_bound(stream, entry, args, work) }
    }
    unsafe fn launch_bound<A, W>(
        &mut self,
        stream: &Rc<Stream<B>>,
        entry: &Entry<B, A, W>,
        args: &A,
        work: &W,
    ) -> Result<LaunchDecision> {
        let decision = self.plan_bound(entry, args, work)?;
        if let LaunchDecision::Run(plan) = decision {
            // SAFETY: the shared path validated owner, context, entry and plan;
            // the invocation's pointer/lifetime requirements belong to the caller.
            unsafe {
                B::submit(&self.context, &mut self.state, stream, entry, args, plan.config)?;
            }
        }
        Ok(decision)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sparse_slots_keep_identity_reuse_and_failed_loads_transactional() {
        let mut loaded = [None, None, None];
        let mut external = BTreeMap::new();
        assert_eq!(
            *cached_slot(&mut loaded, &mut external, Location::Catalogue(2), || Ok(17)).unwrap(),
            17
        );
        assert_eq!(
            *cached_slot(&mut loaded, &mut external, Location::Catalogue(2), || panic!(
                "loaded twice"
            ))
            .unwrap(),
            17
        );
        assert!(
            cached_slot(&mut loaded, &mut external, Location::Catalogue(0), || anyhow::bail!(
                "failed"
            ))
            .is_err()
        );
        assert!(loaded[0].is_none());
        assert_eq!(
            *cached_slot(&mut loaded, &mut external, Location::Catalogue(0), || Ok(11)).unwrap(),
            11
        );
        assert_eq!(
            *cached_slot(&mut loaded, &mut external, Location::Direct("same name"), || Ok(23)).unwrap(),
            23
        );
        assert_eq!(
            *cached_slot(&mut loaded, &mut external, Location::Direct("same name"), || panic!(
                "loaded twice"
            ))
            .unwrap(),
            23
        );
        assert!(
            cached_slot(&mut loaded, &mut external, Location::Direct("retry"), || anyhow::bail!(
                "failed"
            ))
            .is_err()
        );
        assert!(!external.contains_key("retry"));
        assert_eq!(
            *cached_slot(&mut loaded, &mut external, Location::Direct("retry"), || Ok(29)).unwrap(),
            29
        );
        assert_eq!(loaded, [Some(11), None, Some(17)]);
        assert_eq!(external.len(), 2);
        assert!(
            cached_slot(&mut loaded, &mut external, Location::Catalogue(3), || panic!(
                "outside catalogue"
            ))
            .is_err()
        );
    }
}
