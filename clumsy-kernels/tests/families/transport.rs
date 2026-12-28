//! Native CUDA/HIP module owners driving the shared family fixtures: uploads,
//! typed launches through the production loaders, readback and the catalogue
//! coverage report.
#[cfg(feature = "hip")]
use anyhow::Context;
use anyhow::{
    Result,
    ensure,
};
use clumsy_compute::{
    TypedKernel,
    launch::LaunchDecision,
    memory::Global,
};
#[cfg(feature = "cuda")]
use clumsy_kernels::cuda::{
    CudaContext,
    CudaStream,
};
#[cfg(feature = "hip")]
use clumsy_kernels::hip::{
    HipContext,
    HipStream,
};
use clumsy_kernels::{
    Module,
    catalogue::with_variant,
};
use std::collections::{
    BTreeMap,
    BTreeSet,
};

/// Entries per module that the fixtures exercise with nonempty work; raise a
/// floor when fixtures grow. The declared catalogue may be larger.
const EXERCISED_FLOOR: &[(&str, usize)] = &[
    ("unary", 49),
    ("binary", 192),
    ("ternary", 32),
    ("data", 272),
    ("nn", 11),
    ("optim", 1),
    ("reduce", 61),
    ("indexing", 172),
    ("conv", 92),
];

pub enum Backend {
    #[cfg(feature = "hip")]
    Hip {
        modules: clumsy_kernels::Modules<clumsy_gpu_driver::Hip>,
        stream: std::rc::Rc<HipStream>,
    },
    #[cfg(feature = "cuda")]
    Cuda {
        modules: clumsy_kernels::Modules<clumsy_gpu_driver::Cuda>,
        stream: std::rc::Rc<CudaStream>,
    },
}
/// One launch of a fixture: the work the native policy must plan. Zero work must
/// be skipped by the loader, never submitted.
pub struct Step {
    pub work: u64,
}
pub struct Runner {
    backend: Backend,
    seen: BTreeMap<&'static str, BTreeSet<String>>,
    nonempty: BTreeMap<&'static str, BTreeSet<String>>,
    pub dispatches: usize,
    pub comparisons: usize,
}
impl Runner {
    #[cfg(feature = "cuda")]
    pub fn cuda(ordinal: usize) -> Result<Self> {
        let context = CudaContext::new(ordinal)?;
        let stream = context.new_stream()?;
        let modules = clumsy_kernels::Modules::<clumsy_gpu_driver::Cuda>::new(context)?;
        eprintln!("family suite CUDA");
        Ok(Self::with(Backend::Cuda { modules, stream }))
    }
    #[cfg(feature = "hip")]
    pub fn hip(ordinal: usize) -> Result<Self> {
        let context = HipContext::new(ordinal)?;
        let stream = context.new_stream()?;
        let modules = clumsy_kernels::Modules::<clumsy_gpu_driver::Hip>::new(context)?;
        eprintln!("family suite HIP: {}", modules.gfx());
        Ok(Self::with(Backend::Hip { modules, stream }))
    }
    fn with(backend: Backend) -> Self {
        Self {
            backend,
            seen: BTreeMap::new(),
            nonempty: BTreeMap::new(),
            dispatches: 0,
            comparisons: 0,
        }
    }
    fn complete(&self) -> Result<()> {
        // Check the deferred error after the wait so a cleanup error recorded by
        // the wait itself is also observed.
        match &self.backend {
            #[cfg(feature = "hip")]
            Backend::Hip { stream, .. } => {
                let completed = stream.synchronize_raw();
                let deferred = stream.context().check_err();
                completed?;
                deferred?;
                Ok(())
            }
            #[cfg(feature = "cuda")]
            Backend::Cuda { stream, .. } => {
                let completed = stream.synchronize_raw();
                let deferred = stream.context().check_err();
                completed?;
                deferred?;
                Ok(())
            }
        }
    }
    pub fn dispatch<A>(
        &mut self,
        module: &'static Module,
        kernel: TypedKernel<A>,
        initial: &[(u32, Vec<u8>)],
        metadata: &[u8],
        steps: &[Step],
        bind: impl FnMut(usize, &[usize], usize) -> A,
    ) -> Result<Vec<Vec<u8>>> {
        self.dispatch_work(module, (kernel, &()), initial, metadata, steps, bind)
    }
    /// Upload every fixture buffer and the external metadata, launch each step
    /// through the production loader and read every buffer back. The binding
    /// index of `initial` is the fixture's own slot numbering; `bind` receives
    /// the device addresses in that order plus the metadata address.
    pub fn dispatch_work<A, W>(
        &mut self,
        module: &'static Module,
        entry: (TypedKernel<A, W>, &W),
        initial: &[(u32, Vec<u8>)],
        metadata: &[u8],
        steps: &[Step],
        mut bind: impl FnMut(usize, &[usize], usize) -> A,
    ) -> Result<Vec<Vec<u8>>> {
        let (kernel, work) = entry;
        self.seen.entry(module.name()).or_default().insert(kernel.name().into());
        if steps.iter().any(|step| step.work != 0) {
            self.nonempty
                .entry(module.name())
                .or_default()
                .insert(kernel.name().into());
        }
        macro_rules! native {
            ($modules:ident,$stream:ident) => {{
                // The shared native owner completes borrowed uploads before returning.
                let upload = |bytes: &[u8]| -> Result<_> { Ok($stream.clone_htod(bytes)?) };
                let mut storage = initial
                    .iter()
                    .map(|(_, bytes)| upload(bytes))
                    .collect::<Result<Vec<_>>>()?;
                let initial_axes = if metadata.is_empty() { &[0; 8] } else { metadata };
                let mut axes = upload(initial_axes)?;
                let guards: Vec<_> = storage
                    .iter_mut()
                    .map(|buffer| buffer.device_ptr_mut($stream))
                    .collect::<std::result::Result<_, _>>()?;
                let (axes_ptr, axes_guard) = axes.device_ptr_mut($stream)?;
                let addresses: Vec<_> = guards.iter().map(|(pointer, _)| *pointer as usize).collect();
                for (index, step) in steps.iter().enumerate() {
                    let args = bind(index, &addresses, axes_ptr as usize);
                    let decision = unsafe { $modules.launch(module, $stream, &kernel, &args, work)? };
                    ensure!(
                        matches!(decision, LaunchDecision::Skip) == (step.work == 0),
                        "native work policy disagrees with fixture: {} step {index} work {} was {}",
                        kernel.name(),
                        step.work,
                        if matches!(decision, LaunchDecision::Skip) {
                            "skipped"
                        } else {
                            "run"
                        }
                    );
                    if matches!(decision, LaunchDecision::Run(_)) {
                        self.dispatches += 1;
                    }
                }
                drop(guards);
                drop(axes_guard);
                $stream.context().check_err()?;
                let mut output = Vec::new();
                for (buffer, (_, bytes)) in storage.iter().zip(initial) {
                    let mut values = vec![0u8; bytes.len()];
                    $stream.memcpy_dtoh(buffer, &mut values)?;
                    output.push(values);
                }
                let mut axes_values = vec![0u8; initial_axes.len()];
                $stream.memcpy_dtoh(&axes, &mut axes_values)?;
                ensure!(
                    axes_values == initial_axes,
                    "native external metadata was modified"
                );
                // Check each destruction before another owner can consume a
                // recorded cleanup error.
                drop(axes);
                $stream.context().check_err()?;
                for buffer in storage {
                    drop(buffer);
                    $stream.context().check_err()?;
                }
                $stream.synchronize_raw()?;
                $stream.context().check_err()?;
                output
            }};
        }
        let output = match &mut self.backend {
            #[cfg(feature = "hip")]
            Backend::Hip { modules, stream } => native!(modules, stream),
            #[cfg(feature = "cuda")]
            Backend::Cuda { modules, stream } => native!(modules, stream),
        };
        Ok(output)
    }
    pub fn bytes(&mut self, actual: &[u8], expected: &[u8], context: &str) {
        assert_eq!(actual.len(), expected.len(), "{context}: byte length");
        if let Some(at) = actual.iter().zip(expected).position(|(a, b)| a != b) {
            panic!("{context}: byte {at}: {} != {}", actual[at], expected[at]);
        }
        self.comparisons += actual.len();
    }
    pub fn close(&mut self, actual: f64, expected: f64, tolerance: f64, context: &str) {
        assert!(
            (expected.is_nan() && actual.is_nan()) || (actual - expected).abs() <= tolerance,
            "{context}: {actual:?} != {expected:?}, tolerance {tolerance}"
        );
        self.comparisons += 1;
    }
    /// Unsupported launches must be rejected by the loader before anything is
    /// enqueued: a wrong module, a missing module, a descriptor of the wrong
    /// size and overflowing launch arithmetic.
    pub fn negatives(&mut self) -> Result<()> {
        self.complete()?;
        let mut rejected = 0;
        let mut reject = |result: Result<()>, expected: &str| {
            let error = result.expect_err("unsupported launch was accepted");
            assert!(
                format!("{error:#}").contains(expected),
                "expected {expected:?}, got {error:#}"
            );
            rejected += 1;
        };
        let kernel = clumsy_kernels_optim::exports::clumsy_adamw_f32::TYPED;
        static MISSING: Module = Module::new("missing");
        unsafe extern "C" fn host() {}
        let wrong: TypedKernel<[u8; 8]> =
            unsafe { TypedKernel::from_raw(clumsy_compute::Kernel::new(kernel.name(), host), None) };
        let overflow = clumsy_kernels_data::arguments::UniformArgs::<f32, f32> {
            output: Global::new_mut(std::ptr::null_mut()),
            len: 2,
            seed: 0,
            stream: 0,
            offset: u64::MAX,
            min: 0.,
            max: 1.,
        };
        macro_rules! native {
            ($modules:ident, $wrong_descriptor:literal) => {{
                reject(
                    $modules.resources(&clumsy_kernels::DATA, &kernel).map(|_| ()),
                    "data has no entry",
                );
                reject(
                    $modules.resources(&clumsy_kernels::OPTIM, &wrong).map(|_| ()),
                    $wrong_descriptor,
                );
                reject(
                    $modules
                        .plan(&clumsy_kernels::DATA, &overflow.kernel(), &overflow, &())
                        .map(|_| ()),
                    "launch arithmetic overflow",
                );
                $modules
                    .resources(&MISSING, &kernel)
                    .expect_err("missing module was accepted")
            }};
        }
        match &mut self.backend {
            #[cfg(feature = "hip")]
            Backend::Hip { modules, .. } => {
                let error = native!(modules, "the descriptor has 8");
                assert_eq!(
                    error.downcast_ref::<clumsy_kernels::MissingImage>().map(|e| e.0),
                    Some(MISSING.name()),
                    "{error:#}"
                );
            }
            #[cfg(feature = "cuda")]
            Backend::Cuda { modules, .. } => {
                // CUDA compares the ordered parameter list with the embedded PTX's symbol
                // table.
                let error = native!(modules, "host signature");
                assert_eq!(
                    error.downcast_ref::<clumsy_kernels::MissingImage>().map(|e| e.0),
                    Some(MISSING.name()),
                    "{error:#}"
                );
            }
        }
        rejected += 1;
        self.complete()?;
        eprintln!("family suite: {rejected} unsupported launches rejected before dispatch");
        Ok(())
    }
    pub fn native_backend(&self) -> clumsy_compute::launch::Backend {
        match &self.backend {
            #[cfg(feature = "hip")]
            Backend::Hip { modules, .. } => modules.gpu().backend,
            #[cfg(feature = "cuda")]
            Backend::Cuda { modules, .. } => modules.gpu().backend,
        }
    }
    /// Entries the selected backend's artifact declares for a module.
    fn declared(&self, module: &'static Module) -> Result<BTreeSet<String>> {
        with_variant(module, self.native_backend().into(), |_, variant| {
            if module.name() == clumsy_kernels::GGML.name() && !cfg!(feature = "ggml") {
                ensure!(
                    variant.is_none_or(|variant| variant.symbols().is_empty()
                        && variant.hsaco().is_empty()
                        && variant.ptx().is_none()),
                    "unexpected GGML artifact"
                );
                return Ok(BTreeSet::new());
            }
            Ok(match &self.backend {
                #[cfg(feature = "hip")]
                Backend::Hip { modules, .. } => {
                    let image = variant
                        .and_then(|variant| variant.hsaco().iter().find(|image| image.gfx == modules.gfx()))
                        .with_context(|| format!("{}: no code object for {}", module.name(), modules.gfx()))?;
                    clumsy_kernels_artifact::hsaco::entries(image.image)
                        .map_err(anyhow::Error::msg)?
                        .1
                        .into_iter()
                        .map(|entry| entry.name)
                        .collect()
                }
                #[cfg(feature = "cuda")]
                Backend::Cuda { .. } => variant
                    .map(|variant| variant.symbols().iter().map(|symbol| symbol.name.to_owned()).collect())
                    .unwrap_or_default(),
            })
        })
    }
    /// Record a native error on the owning context, as a deferred destructor
    /// failure would, so the completion checks can be exercised.
    pub fn record_error(&self, code: u32) {
        let error = |backend| clumsy_gpu_driver::Error::Native {
            api: clumsy_gpu_driver::NativeApi::Driver(backend),
            code,
        };
        match &self.backend {
            #[cfg(feature = "hip")]
            Backend::Hip { stream, .. } => stream
                .context()
                .record_err::<()>(Err(error(clumsy_compute::launch::Backend::Hip))),
            #[cfg(feature = "cuda")]
            Backend::Cuda { stream, .. } => stream
                .context()
                .record_err::<()>(Err(error(clumsy_compute::launch::Backend::Cuda))),
        }
    }
    /// Every exercised entry must be declared by the backend's artifact and must
    /// have run with nonempty work at least once. The fixtures cover the entries
    /// they were written for, so coverage of the declared catalogue is reported
    /// per module rather than required; each module's exercised count must stay
    /// at or above the floor recorded in `EXERCISED_FLOOR`, so a fixture cannot
    /// silently lose cases.
    pub fn finish(&self) -> Result<()> {
        self.complete()?;
        for module in clumsy_kernels::MODULES {
            let declared = self.declared(module)?;
            let seen = self.seen.get(module.name()).cloned().unwrap_or_default();
            let nonempty = self.nonempty.get(module.name()).cloned().unwrap_or_default();
            let undeclared: Vec<_> = seen.difference(&declared).cloned().collect();
            ensure!(
                undeclared.is_empty(),
                "{}: exercised entries missing from the artifact: {undeclared:?}",
                module.name()
            );
            let empty: Vec<_> = seen.difference(&nonempty).cloned().collect();
            ensure!(
                empty.is_empty(),
                "{}: entries exercised with empty work only: {empty:?}",
                module.name()
            );
            let floor = EXERCISED_FLOOR
                .iter()
                .find(|(name, _)| *name == module.name())
                .map_or(0, |(_, floor)| *floor);
            ensure!(
                nonempty.len() >= floor,
                "{}: {} entries exercised with nonempty work, below the floor of {floor}",
                module.name(),
                nonempty.len()
            );
            if declared.is_empty() {
                continue;
            }
            let unexercised: Vec<_> = declared.difference(&seen).cloned().collect();
            eprintln!(
                "{}: {} of {} declared entries exercised with nonempty work{}",
                module.name(),
                seen.len(),
                declared.len(),
                if unexercised.is_empty() {
                    String::new()
                } else {
                    format!(
                        "; not exercised: {}{}",
                        unexercised.iter().take(8).cloned().collect::<Vec<_>>().join(", "),
                        if unexercised.len() > 8 {
                            format!(" and {} more", unexercised.len() - 8)
                        } else {
                            String::new()
                        }
                    )
                }
            );
        }
        eprintln!(
            "family suite: {} dispatches, {} byte/value comparisons passed",
            self.dispatches, self.comparisons
        );
        Ok(())
    }
}
