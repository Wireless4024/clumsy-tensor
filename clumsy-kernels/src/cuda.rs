//! Indexed context-local module ownership and cached PTX assembly.
//! <https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MODULE.html>
#[cfg(test)]
use crate::BINARY;
use crate::BackendKey;
#[cfg(test)]
use crate::DATA;
use crate::Image;
#[cfg(test)]
use crate::MODULES;
use crate::Module;
use crate::Target;
use crate::Variant;
use crate::catalogue;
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
    },
};
pub use clumsy_gpu_driver::sys::cuda as sys;
use clumsy_gpu_driver::{
    Cuda,
    ErrorKind,
    Module as DriverModule,
};
pub use clumsy_gpu_driver::{
    UseGuard,
    cuda::{
        Buffer as CudaSlice,
        Context as CudaContext,
        Stream as CudaStream,
        check,
    },
};
use std::{
    borrow::Cow,
    boxed::Box,
    cell::{
        Cell,
        OnceCell,
    },
    collections::BTreeMap,
    ffi::CString,
    rc::Rc,
    vec::Vec,
};

#[cfg(test)]
use clumsy_compute::launch::{
    LaunchDecision,
    LaunchPlan,
};

mod compiler;
mod gpu;
use compiler::Compiler;

/// How a loaded slot acquired its executable image; no runtime policy switching.
/// A supplied cubin may differ from the PTX the symbol table describes, so the
/// driver's parameter query checks it instead, where the driver exports one; a
/// bundled one was assembled from that very PTX at build time, so the table
/// applies to it as to compiled code.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModuleSource {
    SuppliedCubin,
    SuppliedPtx,
    EmbeddedCubin,
    CachedCubin,
    CompiledPtx,
    DriverPtx,
}

use crate::native::{
    Entry,
    Function,
    Loaded,
    Modules,
    NativeLoader,
};

// A cooperative grid is bounded by what the driver keeps resident at once; an x of zero asks for all of it.
fn cooperative_grid(
    gpu: &Gpu,
    function: sys::CUfunction,
    config: LaunchConfig,
    api: &sys::Api,
) -> Result<LaunchConfig> {
    ensure!(
        config.workgroup_count[1] == 1 && config.workgroup_count[2] == 1,
        "a cooperative grid is one-dimensional"
    );
    let threads = core::ffi::c_int::try_from(config.workgroup_size.iter().product::<u32>())?;
    let mut per_sm = 0;
    // SAFETY: the caller retains the function's loaded image in the current
    // context; per_sm is a writable driver-sized integer for this query.
    unsafe {
        check(api.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            &mut per_sm,
            function,
            threads,
            config.dynamic_shared_bytes,
        ))
    }
    .context("query the entry's CUDA occupancy")?;
    let per_multiprocessor = u32::try_from(per_sm).unwrap_or(0);
    gpu.resident_grid(per_multiprocessor, config).with_context(|| {
        std::format!(
            "a cooperative grid of {} workgroups with {per_multiprocessor} resident on each of {} multiprocessors",
            config.workgroup_count[0],
            gpu.multiprocessor_count
        )
    })
}
#[doc(hidden)]
pub struct State {
    sm: u32,
    compiler: OnceCell<Option<Compiler>>,
    // Reuse capacity; argument addresses live only through enqueue.
    launch_params: Vec<*mut core::ffi::c_void>,
}
#[doc(hidden)]
pub struct ImageState {
    source: ModuleSource,
    functions: BTreeMap<&'static str, Rc<Function<Cuda>>>,
}

#[doc(hidden)]
pub struct Prepared {
    archive: Option<clumsy_kernels_artifact::archive::ExtractedImage>,
    compiled: Option<Result<compiler::Image>>,
}
impl Loaded<Cuda> {
    fn load_ptx(
        context: &Rc<CudaContext>,
        name: &'static str,
        variant: Option<&Variant>,
        compiler: Option<&Compiler>,
        sm: u32,
    ) -> Result<Self> {
        let ptx = variant
            .and_then(Variant::ptx)
            .ok_or(crate::MissingImage(name, Target::Sm(sm)))?;
        let compiled = compiler
            .context(compiler::AssemblyUnavailable)
            .and_then(|c| c.compile(ptx, sm));
        Self::load_compiled(context, name, variant, compiled)
    }
    fn load_compiled(
        context: &Rc<CudaContext>,
        name: &'static str,
        variant: Option<&Variant>,
        compiled: Result<compiler::Image>,
    ) -> Result<Self> {
        match compiled {
            Ok(image) => Self::load_image(
                context,
                name,
                variant,
                &mut Cow::Owned(image.bytes),
                if image.cached {
                    ModuleSource::CachedCubin
                } else {
                    ModuleSource::CompiledPtx
                },
            ),
            Err(error) if error.is::<compiler::AssemblyUnavailable>() => {
                Self::driver_ptx(context, name, variant).with_context(|| std::format!("PTX fallback: {error:#}"))
            }
            Err(error) => Err(error),
        }
    }
    fn driver_ptx(context: &Rc<CudaContext>, name: &'static str, variant: Option<&Variant>) -> Result<Self> {
        let ptx = variant
            .and_then(Variant::ptx)
            .with_context(|| std::format!("module {name} has no PTX"))?;
        let ptx = clumsy_kernels_artifact::PtxModule::parse(ptx)
            .map_err(anyhow::Error::msg)?
            .into_text();
        let image = match ptx {
            Cow::Borrowed(text) => Cow::Borrowed(text.as_bytes()),
            Cow::Owned(text) => Cow::Owned(text.into_bytes()),
        };
        Self::driver_ptx_image(context, name, image, ModuleSource::DriverPtx)
    }
    fn driver_ptx_image(
        context: &Rc<CudaContext>,
        name: &'static str,
        image: Cow<'static, [u8]>,
        source: ModuleSource,
    ) -> Result<Self> {
        core::ffi::CStr::from_bytes_with_nul(&image).context("expected one NUL-terminated PTX module")?;
        // The driver compiles a whole PTX module when it first loads and keeps the
        // result in its own cache, so the first such load can take minutes in silence.
        static ANNOUNCED: std::sync::Once = std::sync::Once::new();
        ANNOUNCED.call_once(|| {
            log::info!(
                "the NVIDIA driver compiles kernel modules from PTX on their first load, starting with {name}; \
                 this can take minutes and its cache makes later starts fast"
            );
        });
        // SAFETY: the variant supplies trusted PTX code; the check above
        // verifies its terminating NUL. DriverModule retains the complete
        // module bytes and context for the native executable's lifetime.
        let native = unsafe { DriverModule::load(context, image) }
            .with_context(|| std::format!("load driver PTX for {name}"))?;
        Ok(Self {
            native: Rc::new(native),
            fingerprint: Default::default(),
            manifest: Default::default(),
            facts: Default::default(),
            state: ImageState {
                functions: BTreeMap::new(),
                source,
            },
        })
    }
    fn load_archive(
        context: &Rc<CudaContext>,
        state: &State,
        name: &'static str,
        variant: Option<&Variant>,
        archive: &[u8],
        supplied: bool,
        prepared: Option<Prepared>,
    ) -> Result<Self> {
        use clumsy_kernels_artifact::archive::ImageKind;
        let Prepared {
            archive: extracted,
            compiled,
        } = prepared.unwrap_or(Prepared {
            archive: None,
            compiled: None,
        });
        let extracted = match extracted {
            Some(extracted) => extracted,
            None => crate::native::extract_archive(
                archive,
                name,
                clumsy_kernels_artifact::Backend::Cuda,
                &Target::Sm(state.sm),
            )?,
        };
        let mut bytes = Cow::Owned(extracted.bytes.into_vec());
        if extracted.kind == ImageKind::Native {
            return Self::load_image(
                context,
                name,
                variant,
                &mut bytes,
                if supplied {
                    ModuleSource::SuppliedCubin
                } else {
                    ModuleSource::EmbeddedCubin
                },
            );
        }
        let ptx = std::str::from_utf8(&bytes)?;
        let compiled = compiled.unwrap_or_else(|| {
            state
                .compiler
                .get_or_init(Compiler::detect_optional)
                .as_ref()
                .context(compiler::AssemblyUnavailable)
                .and_then(|compiler| compiler.compile(ptx, state.sm))
        });
        match compiled {
            Ok(image) => Self::load_image(
                context,
                name,
                variant,
                &mut Cow::Owned(image.bytes),
                if supplied {
                    ModuleSource::SuppliedPtx
                } else if image.cached {
                    ModuleSource::CachedCubin
                } else {
                    ModuleSource::CompiledPtx
                },
            ),
            Err(error) if error.is::<compiler::AssemblyUnavailable>() => Self::driver_ptx_image(
                context,
                name,
                bytes,
                if supplied {
                    ModuleSource::SuppliedPtx
                } else {
                    ModuleSource::DriverPtx
                },
            ),
            Err(error) => Err(error),
        }
    }
    // Transfer one complete cubin only on success; DriverModule retains its storage.
    fn load_image(
        context: &Rc<CudaContext>,
        name: &'static str,
        variant: Option<&Variant>,
        image: &mut Cow<'static, [u8]>,
        source: ModuleSource,
    ) -> Result<Self> {
        ensure!(image.starts_with(b"\x7fELF"), "{source:?} for {name} is not ELF");
        // Only an unavailable encoding of this module's own PTX can be replaced by JIT.
        // An explicit image, malformed binary or unrelated driver error must surface.
        context.bind_to_thread()?;
        // SAFETY: the selected artifact supplies trusted native code. Its
        // storage is retained by DriverModule, and the successful bind above
        // keeps this context current through the immediate load.
        let native = match unsafe { DriverModule::load_from_bound(context, image) } {
            Err(error)
                if !matches!(source, ModuleSource::SuppliedCubin | ModuleSource::SuppliedPtx)
                    && variant.and_then(Variant::ptx).is_some()
                    && error.kind() == ErrorKind::NoBinaryForGpu =>
            {
                return Self::driver_ptx(context, name, variant)
                    .with_context(|| std::format!("{source:?} has no binary for this GPU: {error}"));
            }
            result => result.with_context(|| std::format!("load {source:?} for {name}"))?,
        };
        Ok(Self {
            native: Rc::new(native),
            fingerprint: Default::default(),
            manifest: Default::default(),
            facts: Default::default(),
            state: ImageState {
                functions: BTreeMap::new(),
                source,
            },
        })
    }
}
// Finish every request before propagating an error. Result order is input order,
// not completion order; successful owners are dropped on partial failure.
fn prepare_modules<T: Send>(
    count: usize,
    workers: usize,
    load: impl Fn(usize) -> Result<T> + Sync,
) -> Result<Box<[T]>> {
    if workers == 1 || count <= 1 {
        return (0..count).map(load).collect::<Vec<_>>().into_iter().collect();
    }
    let mut slots: Vec<_> = (0..count).map(|_| None).collect();
    let pending = std::sync::Mutex::new(slots.iter_mut().enumerate());
    std::thread::scope(|scope| {
        for _ in 0..workers.min(count) {
            scope.spawn(|| {
                loop {
                    let Some((index, slot)) = pending.lock().unwrap().next() else {
                        break;
                    };
                    *slot = Some(
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| load(index)))
                            .unwrap_or_else(|_| Err(anyhow::anyhow!("kernel-module worker panicked"))),
                    );
                }
            });
        }
    });
    slots.into_iter().map(Option::unwrap).collect()
}

fn selected_ptx<'a>(
    variant: Option<&Variant>,
    archive: Option<&'a clumsy_kernels_artifact::archive::ExtractedImage>,
    bundled: bool,
) -> Option<&'a str> {
    if bundled {
        return None;
    }
    if let Some(archive) = archive {
        return (archive.kind == clumsy_kernels_artifact::archive::ImageKind::Ptx)
            .then(|| std::str::from_utf8(&archive.bytes).expect("extracted PTX has validated UTF-8"));
    }
    variant.and_then(Variant::ptx)
}

// Archived PTX and plain PTX share the compiler's concurrency policy. Selected
// native members retain their decoded bytes without starting an assembler.
fn prepare_selected_images(
    variants: &[Option<&Variant>],
    archives: Vec<Option<clumsy_kernels_artifact::archive::ExtractedImage>>,
    bundled: &[bool],
    workers: usize,
    compile: impl Fn(&str) -> Result<compiler::Image> + Sync,
) -> Result<Box<[Option<Prepared>]>> {
    let compiled = prepare_modules(variants.len(), workers, |index| {
        Ok(selected_ptx(variants[index], archives[index].as_ref(), bundled[index]).map(&compile))
    })?;
    Ok(archives
        .into_iter()
        .zip(compiled.into_vec())
        .map(|(archive, compiled)| (archive.is_some() || compiled.is_some()).then_some(Prepared { archive, compiled }))
        .collect())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
#[doc(hidden)]
pub enum Key {
    Image(usize),
    Name(&'static str),
}
fn direct_key(name: &'static str, variant: Option<&Variant>, sm: u32) -> Key {
    if let Some(archive) = variant.and_then(Variant::archive) {
        let image = variant
            .and_then(|variant| variant.cubins().iter().find(|image| image.sm == sm))
            .map_or(archive, |image| image.image);
        Key::Image(image.as_ptr() as usize)
    } else if let Some(ptx) = variant.and_then(Variant::ptx) {
        Key::Image(ptx.as_ptr() as usize)
    } else if let Some(image) = variant.and_then(|variant| variant.cubins().iter().find(|image| image.sm == sm)) {
        Key::Image(image.image.as_ptr() as usize)
    } else {
        Key::Name(name)
    }
}

// Built-in descriptors follow the resolved name. An unregistered external module
// with the same name is still a distinct direct submission, not a catalogue slot.
fn with_resolved<R>(module: &Module, visit: impl FnOnce(Option<usize>, Option<&Variant>) -> R) -> R {
    catalogue::with_variant(module, BackendKey::CUDA, |id, variant| {
        visit(id.map(|id| id.index()), variant)
    })
}

impl NativeLoader for Cuda {
    type State = State;
    type ImageState = ImageState;
    type DirectKey = Key;
    type Prepared = Prepared;
    fn initialize(context: &Rc<CudaContext>) -> Result<(State, Target)> {
        context.bind_to_thread()?;
        let (major, minor) = context.gpu().compute_capability;
        let sm = major * 10 + minor;
        Ok((
            State {
                sm,
                compiler: OnceCell::new(),
                launch_params: Vec::new(),
            },
            Target::Sm(sm),
        ))
    }
    fn preload_catalogue(modules: &mut Modules<Self>) -> Result<()> {
        let sm = modules.state.sm;
        catalogue::with_catalogue(|catalogue| -> Result<()> {
            let entries = catalogue.modules();
            let backend = catalogue.backend(BackendKey::CUDA);
            let variants: Vec<_> = entries
                .iter()
                .map(|module| {
                    backend.and_then(|backend| {
                        catalogue.variant(backend, catalogue.module_id(module.name()).expect("catalogue module"))
                    })
                })
                .collect();
            let bundled: Vec<_> = variants
                .iter()
                .map(|variant| variant.is_some_and(|variant| variant.cubins().iter().any(|image| image.sm == sm)))
                .collect();
            let archives = variants
                .iter()
                .enumerate()
                .map(|(index, variant)| {
                    if bundled[index] {
                        return Ok(None);
                    }
                    variant
                        .and_then(Variant::archive)
                        .map(|bytes| {
                            crate::native::extract_archive(
                                bytes,
                                entries[index].name(),
                                clumsy_kernels_artifact::Backend::Cuda,
                                &Target::Sm(sm),
                            )
                        })
                        .transpose()
                })
                .collect::<Result<Vec<_>>>()?;
            let compiles = (0..entries.len())
                .any(|index| selected_ptx(variants[index], archives[index].as_ref(), bundled[index]).is_some());
            let compiler = if compiles {
                modules.state.compiler.get_or_init(Compiler::detect_optional).as_ref()
            } else {
                None
            };
            // Workers retain bytes/errors only; device owners stay on this thread.
            let workers = compiler.map_or(1, Compiler::module_workers);
            let prepared = prepare_selected_images(&variants, archives, &bundled, workers, |ptx| {
                compiler
                    .context(compiler::AssemblyUnavailable)
                    .and_then(|compiler| compiler.compile(ptx, sm))
            })?;
            for (index, prepared) in prepared.into_vec().into_iter().enumerate() {
                if bundled[index] || prepared.is_some() {
                    modules.slot_at(Some(index), entries[index].name(), variants[index], prepared)?;
                }
            }
            Ok(())
        })?;
        modules.context.bind_to_thread()?;
        Ok(())
    }
    fn direct_key(state: &State, name: &'static str, variant: Option<&Variant>) -> Key {
        direct_key(name, variant, state.sm)
    }
    fn check_host_abi(_: KernelAbi) -> Result<()> {
        Ok(())
    }
    fn load(
        context: &Rc<CudaContext>,
        state: &mut State,
        name: &'static str,
        variant: Option<&Variant>,
        supplied: Option<&mut Image>,
        prepared: Option<Self::Prepared>,
    ) -> Result<Loaded<Self>> {
        let sm = state.sm;
        if let Some(image) = supplied {
            return match image {
                Image::Raw { bytes, .. } => {
                    Loaded::<Cuda>::load_image(context, name, variant, bytes, ModuleSource::SuppliedCubin)
                }
                Image::Archive { bytes, .. } => {
                    Loaded::<Cuda>::load_archive(context, state, name, variant, bytes, true, None)
                }
            }
            .with_context(|| std::format!("load supplied image {name} (sm_{sm})"));
        }
        if let Some(cubin) = variant.and_then(|variant| variant.cubins().iter().find(|image| image.sm == sm)) {
            return Loaded::<Cuda>::load_image(
                context,
                name,
                variant,
                &mut Cow::Borrowed(cubin.image),
                ModuleSource::EmbeddedCubin,
            );
        }
        if let Some(archive) = variant.and_then(Variant::archive) {
            return Loaded::<Cuda>::load_archive(context, state, name, variant, archive, false, prepared);
        }
        let result = if let Some(compiled) = prepared.and_then(|prepared| prepared.compiled) {
            Loaded::<Cuda>::load_compiled(context, name, variant, compiled)
        } else {
            let compiler = state.compiler.get_or_init(Compiler::detect_optional).as_ref();
            Loaded::<Cuda>::load_ptx(context, name, variant, compiler, sm)
        };
        result.with_context(|| std::format!("load module {name} (sm_{sm})"))
    }
    fn bind_entry(
        loaded: &mut Loaded<Self>,
        module_name: &'static str,
        variant: Option<&Variant>,
        name: &'static str,
        abi: KernelAbi,
    ) -> Result<Rc<Function<Self>>> {
        if !matches!(
            loaded.state.source,
            ModuleSource::SuppliedCubin | ModuleSource::SuppliedPtx
        ) && let Some(variant) = variant
            && let Some(symbol) = variant.declared_symbol(module_name, name)?
        {
            ensure!(
                symbol.cuda_params.len() == abi.params.len()
                    && symbol
                        .cuda_params
                        .iter()
                        .zip(abi.params)
                        .all(|(&(offset, layout), p)| offset == p.offset
                            && layout.size() == p.layout.size()
                            && layout.align() >= p.layout.align()),
                "kernel {name}: PTX parameters differ from the host signature"
            );
        }
        if let Some(function) = loaded.state.functions.get(name) {
            let geometry = |p: &clumsy_compute::ParamAbi| (p.offset, p.layout.size());
            ensure!(
                core::ptr::eq(function.abi.params, abi.params)
                    || function
                        .abi
                        .params
                        .iter()
                        .map(geometry)
                        .eq(abi.params.iter().map(geometry)),
                "cached kernel {name} argument layout differs"
            );
            return Ok(function.clone());
        }
        let raw = loaded
            .native
            .function(&CString::new(name)?)
            .map_err(|error| {
                // The host table is the union of every target's entries, and an
                // image exports some entries only for a processor with their
                // instruction, so any image may lack a name the table declares.
                if error.kind() == ErrorKind::NotFound {
                    anyhow::Error::new(crate::SymbolError::Missing {
                        module: module_name,
                        name,
                    })
                    .context(error)
                } else {
                    error.into()
                }
            })
            .with_context(|| std::format!("resolve {module_name}::{name}"))?;
        let api = loaded.native.device().api();
        // A driver without the parameter query cannot report a kernel's parameter
        // list, so there the kernel is launched on the host signature unchecked.
        if let Some(param_info) = api.param_info() {
            let expected = abi.params.len();
            // The driver rejects the first index past a kernel's parameters, so the
            // count is found by asking, up to one past the host's. That needs no
            // direct count query, which only newer drivers export.
            let mut count = 0;
            while count <= expected {
                let (mut offset, mut actual) = (0, 0);
                // SAFETY: loaded.native owns this resolved function in the bound
                // context; both output references have the driver's usize type. An
                // index past the parameters only makes the driver return an error.
                let status = unsafe { param_info(raw, count, &mut offset, &mut actual) };
                if status == sys::cudaError_enum_CUDA_ERROR_INVALID_VALUE {
                    break;
                }
                check(status)?;
                count += 1;
            }
            ensure!(
                count <= expected,
                "kernel {name} takes more than {expected} parameters, the number in the host signature"
            );
            ensure!(
                count == expected,
                "kernel {name} takes {count} parameters, the host signature expects {expected}"
            );
            for (index, param) in abi.params.iter().enumerate() {
                let (mut offset, mut actual) = (0, 0);
                // SAFETY: index is below the count just queried for this live
                // function; both output references have the driver's usize type.
                unsafe { check(param_info(raw, index, &mut offset, &mut actual))? };
                ensure!(
                    (offset, actual) == (param.offset, param.layout.size()),
                    "kernel {name} parameter {index}: offset {offset}, bytes {actual}; host {} expects offset {}, bytes {}",
                    param.type_name(),
                    param.offset,
                    param.layout.size()
                );
            }
        }
        let resources = gpu::resources(raw, api)?;
        let function = Rc::new(Function {
            raw,
            abi,
            gpu: *loaded.native.device().gpu(),
            resources: Cell::new(resources),
            image: loaded.native.clone(),
        });
        loaded.state.functions.insert(name, function.clone());
        Ok(function)
    }
    fn image_gpu(loaded: &Loaded<Self>) -> Gpu {
        *loaded.native.device().gpu()
    }
    fn read_fact<F: crate::ImageFact>(
        native: &DriverModule<Self>,
        _: &ImageState,
        manifest: &crate::image_fact::ManifestCache,
        module_name: &'static str,
    ) -> Result<F::Value> {
        let gpu = *native.device().gpu();
        let target = Target::Sm(gpu.compute_capability.0 * 10 + gpu.compute_capability.1);
        let exports = |name: &core::ffi::CStr| match native.function(name) {
            Ok(_) => Ok(true),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
            Err(error) => Err(error.into()),
        };
        let read_manifest = || {
            manifest.read(|| {
                clumsy_kernels_artifact::image_manifest(native.image(), clumsy_compute::image::ImageBackend::Cuda)
                    .map_err(anyhow::Error::msg)
            })
        };
        F::read(&crate::ImageReader {
            module: module_name,
            target: &target,
            gpu,
            bytes: native.image(),
            sections: None,
            exports: &exports,
            manifest: &read_manifest,
        })
    }
    fn cooperative(
        context: &Rc<CudaContext>,
        _: &State,
        function: &Function<Self>,
        config: LaunchConfig,
    ) -> Result<LaunchConfig> {
        let config = cooperative_grid(context.gpu(), function.raw, config, context.api())?;
        function.gpu.validate(&function.resources.get(), &config)?;
        Ok(config)
    }
    unsafe fn submit<A, W>(
        context: &Rc<CudaContext>,
        state: &mut State,
        stream: &Rc<CudaStream>,
        entry: &Entry<Self, A, W>,
        args: &A,
        config: LaunchConfig,
    ) -> Result<()> {
        let function = &entry.function;

        crate::profiling::measure(entry.name(), || -> Result<()> {
            let (grid, block, shared) = (
                config.workgroup_count,
                config.workgroup_size,
                u32::try_from(config.dynamic_shared_bytes)?,
            );
            #[cfg(feature = "fastrace")]
            let mut gpu = clumsy_gpu_driver::profiling::gpu_span(stream, "kernel", entry.name());
            // The driver copies each argument value from its address during enqueue.
            let base = core::ptr::from_ref(args).cast::<u8>();
            let params = &mut state.launch_params;
            params.extend(
                function
                    .abi
                    .params
                    .iter()
                    .map(|p| base.wrapping_add(p.offset).cast_mut().cast()),
            );
            let submitted = if config.cooperative {
                check(context.api().cuLaunchCooperativeKernel(
                    function.raw,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    shared,
                    stream.cu_stream(),
                    params.as_mut_ptr(),
                ))
            } else {
                check(context.api().cuLaunchKernel(
                    function.raw,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    shared,
                    stream.cu_stream(),
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ))
            }
            .with_context(|| std::format!("launch {}::{}", entry.module_name, entry.name()));
            params.clear();
            #[cfg(feature = "fastrace")]
            if submitted.is_err() {
                gpu.submission_failed();
            }
            submitted?;
            Ok(())
        })?;

        Ok(())
    }
}
impl Modules<Cuda> {
    /// Inspect selection without loading; None until the descriptor has loaded.
    pub fn source(&self, module: &Module) -> Option<ModuleSource> {
        with_resolved(module, |index, variant| match index {
            Some(index) => self.loaded.get(index)?.as_ref().map(|m| m.state.source),
            None => self
                .external
                .get(&direct_key(module.name(), variant, self.state.sm))
                .map(|m| m.state.source),
        })
    }
    /// Inspect retained bytes and source. DriverPtx bytes are JIT input, not a cubin.
    pub fn inspect_image<R>(&mut self, module: &Module, inspect: impl FnOnce(ModuleSource, &[u8]) -> R) -> Result<R> {
        let loaded = self.slot(module)?;
        Ok(inspect(loaded.state.source, loaded.native.image()))
    }
    /// Set one entry's dynamic shared-memory limit (the driver default is 48 KiB
    /// less its static use; lowering is allowed), up to the device opt-in ceiling,
    /// then requery its resources so later plans validate against the configured
    /// limit. If the requery fails after the attribute took effect, the cache keeps
    /// the previous limit until a later call succeeds.
    pub fn set_max_dynamic_shared_bytes<A, W>(
        &mut self,
        module: &Module,
        kernel: &TypedKernel<A, W>,
        bytes: usize,
    ) -> Result<KernelResources> {
        let function = self.function(module, kernel.name(), kernel.abi())?;
        let current = function.resources.get();
        let total = bytes
            .checked_add(current.static_shared_bytes)
            .context("shared memory overflow")?;
        ensure!(
            total <= self.gpu().shared_bytes_per_workgroup_optin,
            "{}::{} needs {total} shared bytes; the device opt-in limit is {}",
            module.name(),
            kernel.name(),
            self.gpu().shared_bytes_per_workgroup_optin
        );
        if current.max_dynamic_shared_bytes == bytes {
            return Ok(current);
        }
        // SAFETY: function retains its image and was resolved in this bound
        // context. The checked total and i32 conversion bound the attribute.
        unsafe {
            check(self.context.api().cuFuncSetAttribute(
                function.raw,
                sys::CUfunction_attribute_enum_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                i32::try_from(bytes)?,
            ))
        }
        .with_context(|| {
            std::format!(
                "configure dynamic shared memory of {}::{}",
                module.name(),
                kernel.name()
            )
        })?;
        let resources = gpu::resources(function.raw, self.context.api())?;
        function.resources.set(resources);
        Ok(resources)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SymbolError;
    use clumsy_compute::launch::LaunchContext;
    use std::sync::{
        Barrier,
        atomic::{
            AtomicUsize,
            Ordering,
        },
    };

    fn ptx(module: &Module) -> Option<&'static str> {
        with_resolved(module, |_, variant| variant.and_then(Variant::ptx))
    }
    fn cubins(module: &Module) -> &'static [crate::CubinImage] {
        with_resolved(module, |_, variant| variant.map(Variant::cubins).unwrap_or(&[]))
    }
    fn symbols(module: &Module) -> &'static [crate::Symbol] {
        with_resolved(module, |_, variant| variant.map(Variant::symbols).unwrap_or(&[]))
    }
    #[cfg(feature = "built-in")]
    fn check_symbol(module: &Module, name: &'static str, bytes: usize, align: usize) -> Result<(), SymbolError> {
        with_resolved(module, |_, variant| {
            variant.expect("CUDA variant").check(module.name(), name, bytes, align)
        })
    }
    fn in_full_catalogue(module: &Module) -> bool {
        module.name() != crate::GGML.name() || cfg!(feature = "ggml")
    }

    #[test]
    fn archived_ptx_prepares_concurrently_and_native_members_skip_assembly() {
        use clumsy_kernels_artifact::archive::{
            ExtractedImage,
            ImageKind,
        };
        let selected = |kind, bytes: &[u8]| {
            Some(ExtractedImage {
                kind,
                bytes: bytes.into(),
            })
        };
        let archives = vec![
            selected(ImageKind::Ptx, b"first archived PTX\0"),
            selected(ImageKind::Ptx, b"second archived PTX\0"),
            selected(ImageKind::Native, b"selected native member"),
        ];
        let started = std::sync::Mutex::new(0);
        let changed = std::sync::Condvar::new();
        let prepared = prepare_selected_images(&[None, None, None], archives, &[false; 3], 2, |ptx| {
            let mut count = started.lock().unwrap();
            *count += 1;
            changed.notify_all();
            let (count, timeout) = changed
                .wait_timeout_while(count, std::time::Duration::from_secs(2), |count| *count < 2)
                .unwrap();
            ensure!(
                !timeout.timed_out(),
                "the two archived PTX preparations did not overlap"
            );
            drop(count);
            // Orchestration-only bytes; no compiler or native driver consumes them.
            Ok(compiler::Image {
                bytes: ptx.as_bytes().to_vec(),
                cached: false,
            })
        })
        .unwrap();
        assert_eq!(*started.lock().unwrap(), 2);
        for (index, expected) in [b"first archived PTX\0".as_slice(), b"second archived PTX\0"]
            .into_iter()
            .enumerate()
        {
            let image = prepared[index].as_ref().unwrap();
            assert_eq!(image.compiled.as_ref().unwrap().as_ref().unwrap().bytes, expected);
        }
        let native = prepared[2].as_ref().unwrap();
        assert!(native.compiled.is_none());
        assert_eq!(&*native.archive.as_ref().unwrap().bytes, b"selected native member");
    }

    #[test]
    #[ignore = "requires CUDA and CLUMSY_IMAGE_STORE containing published binary images"]
    fn published_store_supplies_the_exact_binary_image() {
        let directory = std::env::var_os("CLUMSY_IMAGE_STORE").unwrap();
        let supplied = Image::from_directory(std::path::Path::new(&directory)).unwrap();
        let context = CudaContext::new(0).unwrap();
        let module = Module::new("binary");
        let mut modules = Modules::with_images(context, supplied).unwrap();
        modules
            .resources(&module, &crate::binary::exports::clumsy_add_f32_contiguous::TYPED)
            .unwrap();
        assert_eq!(modules.source(&module), Some(ModuleSource::SuppliedCubin));
    }

    #[test]
    #[ignore = "requires a CUDA device; run explicitly with --ignored"]
    fn image_facts_cache_both_answers_and_retry_native_failures() {
        struct ExportFact;
        impl crate::ImageFact for ExportFact {
            type Value = bool;
            fn read(image: &crate::ImageReader<'_>) -> Result<bool> {
                image.has_export(c"test_fact_export").context("probe test export")
            }
        }
        const PRESENT: &str = ".version 8.0\n.target sm_70\n.address_size 64\n.visible .entry test_fact_export(.param .u32 unused) { ret; }\n\0";
        const ABSENT: &str =
            ".version 8.0\n.target sm_70\n.address_size 64\n.visible .entry unrelated(.param .u32 unused) { ret; }\n\0";
        let context = CudaContext::new(0).unwrap();
        let mut modules = Modules::lazy(context.clone()).unwrap();
        for (ptx, expected) in [(PRESENT, true), (ABSENT, false)] {
            let module = Module::new("facts").with_variant(Variant::new(BackendKey::CUDA).with_ptx(ptx));
            let alias = Module::new("facts_alias").with_variant(Variant::new(BackendKey::CUDA).with_ptx(ptx));
            assert!(modules.source(&module).is_none());
            modules.preload(&module).unwrap();
            let source = modules.source(&module);
            let sentinel = clumsy_gpu_driver::Error::Invalid("fact lookup sentinel");
            context.record_err::<()>(Err(sentinel.clone()));
            let error = modules.image_fact::<ExportFact>(&module).unwrap_err();
            assert!(matches!(
                error.downcast_ref::<clumsy_gpu_driver::Error>(),
                Some(clumsy_gpu_driver::Error::Invalid("fact lookup sentinel"))
            ));
            assert!(std::format!("{error:#}").contains("probe test export"));
            assert_eq!(modules.source(&module), source);
            assert_eq!(*modules.image_fact::<ExportFact>(&module).unwrap(), expected);
            context.record_err::<()>(Err(sentinel.clone()));
            assert_eq!(*modules.image_fact::<ExportFact>(&alias).unwrap(), expected);
            assert!(matches!(
                context.check_err(),
                Err(clumsy_gpu_driver::Error::Invalid("fact lookup sentinel"))
            ));
        }
        assert_eq!(modules.external.len(), 2);
    }

    #[test]
    #[ignore = "requires CUDA, ptxas and CLUMSY_MANIFEST_PTX built for sm_80 / PTX 8.8"]
    fn emitted_manifest_survives_assembly_and_jit_and_is_shared_by_readers() {
        use crate::image_fact::ManifestRecord;
        let path = std::env::var_os("CLUMSY_MANIFEST_PTX").unwrap();
        let source = std::fs::read_to_string(path).unwrap();
        let ptx: &'static str = std::format!("{}\0", source.trim_end_matches('\0')).leak();
        let context = CudaContext::new(0).unwrap();
        for driver_jit in [false, true] {
            let module = Module::new("emitted_manifest").with_variant(Variant::new(BackendKey::CUDA).with_ptx(ptx));
            let alias = Module::new("manifest_alias").with_variant(Variant::new(BackendKey::CUDA).with_ptx(ptx));
            let mut modules = Modules::lazy(context.clone()).unwrap();
            if driver_jit {
                assert!(modules.state.compiler.set(None).is_ok());
            }
            modules.preload(&module).unwrap();
            if driver_jit {
                assert_eq!(modules.source(&module), Some(ModuleSource::DriverPtx));
            } else {
                assert!(matches!(
                    modules.source(&module),
                    Some(ModuleSource::CompiledPtx | ModuleSource::CachedCubin)
                ));
            }
            context.record_err::<()>(Err(clumsy_gpu_driver::Error::Invalid("manifest reads do not bind")));
            let (manifest, address, elf) = modules.image_fact::<ManifestRecord<0>>(&module).unwrap().clone();
            assert_eq!(manifest.backend, clumsy_compute::image::ImageBackend::Cuda);
            assert_eq!(manifest.cpu, "sm_80");
            assert_eq!(manifest.ptx, Some(88));
            assert_eq!(manifest.wave, 32);
            assert_eq!(
                manifest
                    .package_features
                    .as_deref()
                    .unwrap()
                    .split(',')
                    .collect::<std::collections::BTreeSet<_>>(),
                ["dtype-f32", "kernel-add", "selected-dtypes", "selected-kernels"]
                    .into_iter()
                    .collect()
            );
            assert_eq!(manifest.capabilities, clumsy_compute::image::Capabilities::NONE);
            assert_eq!(elf, !driver_jit);
            let second = modules.image_fact::<ManifestRecord<1>>(&alias).unwrap();
            assert_eq!(second.0, manifest);
            assert_eq!(second.1, address);
            assert_eq!(modules.external.len(), 1);
            assert!(matches!(
                context.check_err(),
                Err(clumsy_gpu_driver::Error::Invalid("manifest reads do not bind"))
            ));
            let add = crate::binary::exports::clumsy_add_f32_contiguous::TYPED;
            modules.function(&module, add.name(), add.abi()).unwrap();
        }
        context.synchronize().unwrap();
    }

    #[test]
    #[ignore = "requires CUDA SM89 and CLUMSY_DENSE_LOW_CUBIN with an NN sm_89 / PTX 8.3 image"]
    fn dense_selection_uses_the_compiled_image_mode() {
        use crate::nn::{
            arguments::WideMatmulArgs,
            matmul::{
                GemmLaunch,
                MatmulChoice,
                mma::{
                    MmaMatmulKernel,
                    MmaTile,
                },
            },
        };
        use clumsy_compute::{
            F8E4M3FN,
            F16,
            Scalar,
            image::MmaImplementation,
            memory::Global,
            nn::Gemm,
        };
        fn args<T: Scalar>() -> WideMatmulArgs<T> {
            let k = MmaTile::Wide.shape::<T>()[2] as u64;
            WideMatmulArgs {
                lhs: Global::new(core::ptr::null()),
                rhs: Global::new(core::ptr::null()),
                output: Global::new_mut(core::ptr::null_mut()),
                len: 64 * 128,
                m: 64,
                n: 128,
                k,
                lhs_strides: [k, 1],
                rhs_strides: [128, 1],
                axes: Global::new(core::ptr::null()),
                batch_rank: 0,
            }
        }
        let bytes = std::fs::read(std::env::var_os("CLUMSY_DENSE_LOW_CUBIN").unwrap()).unwrap();
        let module = Module::new("dense_low_ptx");
        let context = CudaContext::new(0).unwrap();
        let stream = context.new_stream().unwrap();
        let mut modules = Modules::with_images(
            context.clone(),
            std::vec![Image::Raw {
                module: Cow::Borrowed(module.name()),
                target: Target::Sm(89),
                bytes: Cow::Owned(bytes),
            }],
        )
        .unwrap();
        assert_eq!(modules.gpu().compute_capability, (8, 9));
        let record = &modules
            .image_fact::<crate::image_fact::ManifestRecord<0>>(&module)
            .unwrap()
            .0;
        assert_eq!(record.cpu, "sm_89");
        assert_eq!(record.ptx, Some(83));
        let modes = *modules.image_fact::<crate::gemm::DenseMma>(&module).unwrap();
        assert_eq!(modes.e4m3_f32, MmaImplementation::Software);
        assert_eq!(modes.e4m3_f16, MmaImplementation::Software);
        assert_eq!(modes.f16_f32, MmaImplementation::Native);
        let fp8 = args::<F8E4M3FN>();
        let kernel = F8E4M3FN::mma_kernel(Gemm::default(), MmaTile::Wide).unwrap();
        // The software MMA entry exists and its real resources admit this work.
        // Image implementation, rather than absence or geometry, must reject it.
        assert!(matches!(
            modules.plan(&module, &kernel, &fp8, &GemmLaunch::default()).unwrap(),
            clumsy_compute::launch::LaunchDecision::Run(_)
        ));
        let mut runtime = crate::ModuleRuntime::cuda(&module, &mut modules, &stream);
        assert!(matches!(
            runtime.dense_kernel(&fp8, Gemm::default()).unwrap(),
            Some(MatmulChoice::Alu(_))
        ));
        assert!(matches!(
            runtime.dense_kernel(&args::<F16>(), Gemm::default()).unwrap(),
            Some(MatmulChoice::Mma { .. } | MatmulChoice::NarrowMma { .. })
        ));
        context.synchronize().unwrap();
    }

    #[test]
    #[ignore = "requires a CUDA device; run explicitly with --ignored"]
    fn dense_alu_selection_does_not_load_an_image() {
        use crate::nn::{
            arguments::WideMatmulArgs,
            matmul::MatmulChoice,
        };
        use clumsy_compute::memory::Global;
        let context = CudaContext::new(0).unwrap();
        let stream = context.new_stream().unwrap();
        let mut modules = Modules::lazy(context).unwrap();
        let module = Module::new("missing_dense_image");
        let args = WideMatmulArgs::<f32> {
            lhs: Global::new(core::ptr::null()),
            rhs: Global::new(core::ptr::null()),
            output: Global::new_mut(core::ptr::null_mut()),
            len: 1024,
            m: 32,
            n: 32,
            k: 32,
            lhs_strides: [32, 1],
            rhs_strides: [32, 1],
            axes: Global::new(core::ptr::null()),
            batch_rank: 0,
        };
        let mut runtime = crate::ModuleRuntime::cuda(&module, &mut modules, &stream);
        assert!(matches!(
            runtime
                .dense_kernel(&args, clumsy_compute::nn::Gemm::default())
                .unwrap(),
            Some(MatmulChoice::Alu(_))
        ));
        assert!(modules.external.is_empty());
        assert!(modules.source(&module).is_none());
    }

    #[test]
    #[ignore = "requires CUDA; --no-default-features --features cuda,kernel-udiv,dtype-f64"]
    fn selected_builtin_keeps_empty_slots_and_eager_loading() {
        use crate::DATA;
        use crate::UNARY;
        use crate::unary::UnaryKernel;
        use clumsy_compute::ops::{
            UAdd,
            UDiv,
        };
        assert_eq!(
            MODULES.iter().map(|m| m.name()).collect::<Vec<_>>(),
            [
                "unary",
                "data",
                "nn",
                "optim",
                "reduce",
                "indexing",
                "conv",
                "binary",
                "ternary",
                "ggml",
                "transformer"
            ]
        );
        let entries = clumsy_kernels_artifact::PtxModule::parse(ptx(&UNARY).unwrap())
            .unwrap()
            .entries()
            .unwrap();
        assert_eq!(entries.len(), 3);
        for module in &MODULES[1..] {
            assert!(ptx(module).is_none());
        }
        let context = CudaContext::new(0).unwrap();
        let mut modules = Modules::new(context).unwrap();
        assert!(modules.source(&UNARY).is_some());
        for module in &MODULES[1..] {
            assert!(modules.source(module).is_none());
        }
        modules
            .resources(&UNARY, &<UDiv<f64> as UnaryKernel<f64>>::CONTIGUOUS)
            .unwrap();
        assert!(
            modules
                .resources(&UNARY, &<UAdd<f64> as UnaryKernel<f64>>::CONTIGUOUS)
                .is_err()
        );
        assert!(modules.preload(&DATA).is_err());
    }

    #[test]
    fn parallel_work_overlaps_but_slots_remain_in_catalogue_order() {
        let barrier = Barrier::new(2);
        let result = prepare_modules(6, 2, |index| {
            barrier.wait();
            Ok((index, std::thread::current().id()))
        })
        .unwrap();
        assert!(
            result
                .iter()
                .enumerate()
                .all(|(expected, (index, _))| expected == *index)
        );
        assert_eq!(
            result
                .iter()
                .map(|(_, id)| id)
                .collect::<std::collections::HashSet<_>>()
                .len(),
            2
        );
    }

    #[test]
    fn partial_parallel_failure_joins_all_workers_and_drops_successful_owners() {
        struct Owner<'a>(&'a AtomicUsize);
        impl Drop for Owner<'_> {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let completed = AtomicUsize::new(0);
        let dropped = AtomicUsize::new(0);
        let result = prepare_modules(4, 2, |index| {
            completed.fetch_add(1, Ordering::SeqCst);
            if index == 1 {
                anyhow::bail!("one module failed");
            }
            Ok(Owner(&dropped))
        });
        assert!(result.is_err());
        assert_eq!(completed.load(Ordering::SeqCst), 4);
        assert_eq!(dropped.load(Ordering::SeqCst), 3);
    }

    #[test]
    #[ignore = "requires a CUDA driver/device; run explicitly with --ignored"]
    fn module_slots_follow_catalogue_and_functions_are_reused() {
        let mut modules = Modules::new(CudaContext::new(0).unwrap()).unwrap();
        assert_eq!(
            modules.loaded.len(),
            catalogue::with_catalogue(|catalogue| catalogue.modules().len())
        );
        for module in MODULES {
            assert_eq!(
                modules.source(module).is_some(),
                in_full_catalogue(module),
                "{}",
                module.name()
            );
        }
        let functions = |modules: &mut Modules<Cuda>| modules.slot(&BINARY).unwrap().state.functions.len();
        assert_eq!(functions(&mut modules), 0);
        let flat = crate::binary::exports::clumsy_add_f32_contiguous::TYPED;
        let first = modules.function(&BINARY, flat.name(), flat.abi()).unwrap();
        let cached = modules.function(&BINARY, flat.name(), flat.abi()).unwrap();
        assert_eq!(first.raw, cached.raw);
        assert_eq!(
            modules.loaded.len(),
            catalogue::with_catalogue(|catalogue| catalogue.modules().len())
        );
        assert_eq!(functions(&mut modules), 1);
        assert!(
            modules
                .function(&BINARY, flat.name(), KernelAbi::of::<[u64; 6]>())
                .is_err()
        );
        modules
            .resources(&BINARY, &crate::binary::exports::clumsy_add_f32_strided::TYPED)
            .unwrap();
        assert_eq!(functions(&mut modules), 2);
    }

    #[test]
    #[ignore = "requires a CUDA device and ptxas; run explicitly with --ignored"]
    fn supplied_images_override_compilation_and_missing_versions_fall_back() {
        let context = CudaContext::new(0).unwrap();
        let (major, minor) = context.gpu().compute_capability;
        let sm = major * 10 + minor;
        let compiler = Compiler::detect().unwrap();
        let compiled = compiler.compile(ptx(&BINARY).unwrap(), sm).unwrap();
        let supplied = || Image::Raw {
            module: Cow::Borrowed(BINARY.name()),
            target: Target::Sm(sm),
            bytes: Cow::Owned(compiled.bytes.clone()),
        };
        let ignored = || Image::Raw {
            module: Cow::Borrowed(BINARY.name()),
            target: Target::Sm(sm + 1),
            bytes: Cow::Borrowed(b"not loaded"),
        };
        let mut modules = Modules::with_images(context.clone(), std::vec![ignored(), supplied()]).unwrap();
        modules.preload(&BINARY).unwrap();
        assert_eq!(modules.source(&BINARY), Some(ModuleSource::SuppliedCubin));
        let flat = crate::binary::exports::clumsy_add_f32_contiguous::TYPED;
        modules.function(&BINARY, flat.name(), flat.abi()).unwrap();
        let mut duplicates = Modules::with_images(context.clone(), std::vec![supplied(), supplied()]).unwrap();
        assert!(duplicates.preload(&BINARY).is_err());
        assert_eq!(duplicates.images.len(), 2);
        // Nonmatching targets must never reach the driver, regardless of payload.
        let mut fallback = Modules::with_images(context, std::vec![ignored()]).unwrap();
        fallback.preload(&BINARY).unwrap();
        assert!(matches!(
            fallback.source(&BINARY),
            Some(ModuleSource::CachedCubin | ModuleSource::EmbeddedCubin)
        ));
        drop(compiled);
        modules
            .resources(&BINARY, &crate::binary::exports::clumsy_sub_f32_contiguous::TYPED)
            .unwrap();
    }

    #[test]
    #[ignore = "requires a CUDA device; run explicitly with --ignored"]
    fn driver_ptx_fallback_and_partial_native_load_cleanup() {
        let context = CudaContext::new(0).unwrap();
        let (major, minor) = context.gpu().compute_capability;
        let sm = major * 10 + minor;
        let baseline = Rc::strong_count(&context);
        let good = Module::new("test_good").with_variant(Variant::new(BackendKey::CUDA).with_ptx(concat!(
            ".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry test_good() {\n",
            "// LAUNCH_BOUNDS: maxntid=256,1,1 minnctapersm=2\nret; }\0"
        )));
        let bad = Module::new("test_bad").with_variant(Variant::new(BackendKey::CUDA).with_ptx(concat!(
            ".version 7.0\n.target sm_70\n.address_size 64\n",
            ".visible .entry test_bad() { invalid_opcode; }\0"
        )));
        let modules = [&good, &bad]
            .into_iter()
            .map(|module| {
                with_resolved(module, |_, variant| {
                    Loaded::<Cuda>::load_ptx(&context, module.name(), variant, None, sm)
                })
            })
            .collect::<Result<Vec<_>>>();
        let error = modules.err().expect("the invalid instruction must reach CUDA");
        assert!(error.is::<clumsy_gpu_driver::Error>(), "{error:#}");
        assert_eq!(Rc::strong_count(&context), baseline);
        let loaded = with_resolved(&good, |_, variant| {
            Loaded::<Cuda>::load_ptx(&context, good.name(), variant, None, sm)
        })
        .unwrap();
        assert_eq!(loaded.state.source, ModuleSource::DriverPtx);
        context.bind_to_thread().unwrap();
        let kernel = loaded.native.function(c"test_good").unwrap();
        assert_eq!(
            gpu::resources(kernel, context.api())
                .unwrap()
                .max_work_items_per_workgroup,
            256
        );
        drop(loaded);
        assert_eq!(Rc::strong_count(&context), baseline);
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn tuning_namespaces_on_one_external_image() {
        const PTX: &str = ".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry noop() { ret; }\0";
        let mut modules = Modules::lazy(CudaContext::new(0).unwrap()).unwrap();
        let mut cache = |name| {
            modules
                .module_tuning(&Module::new(name).with_variant(Variant::new(BackendKey::CUDA).with_ptx(PTX)))
                .unwrap()
                .cache::<crate::gemm::GemmImpl>()
        };
        let a = cache("external_a");
        assert!(!Rc::ptr_eq(&a, &cache("external_b")));
        assert!(Rc::ptr_eq(&a, &cache("external_a")));
        assert_eq!(modules.external.len(), 1);
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn resolved_entries_reuse_lookup_and_retain_images() {
        use clumsy_compute::launch::PlanResult;
        #[repr(C)]
        struct Args {
            output: u64,
            value: u32,
            reserved: u32,
        }
        unsafe extern "C" fn host(args: Args) {
            // SAFETY: the caller supplies a writable output for this entry.
            unsafe { (args.output as *mut u32).write(args.value) };
        }
        fn policy(_: &Args, _: &(), _: &LaunchContext<'_>) -> PlanResult {
            Ok(LaunchDecision::Run(LaunchPlan {
                work_items: 1,
                config: LaunchConfig {
                    workgroup_count: [1, 1, 1],
                    workgroup_size: [1, 1, 1],
                    dynamic_shared_bytes: 0,
                    cooperative: false,
                },
            }))
        }
        let module = Module::new("retained_cuda").with_variant(Variant::new(BackendKey::CUDA).with_ptx(concat!(
            ".version 7.0\n.target sm_70\n.address_size 64\n",
            ".visible .entry retained_cuda(.param .align 8 .b8 args[16]) {\n",
            "  .reg .b64 %rd; .reg .b32 %r; ld.param.u64 %rd, [args];\n",
            "  ld.param.u32 %r, [args+8]; st.global.u32 [%rd], %r; ret; }\n\0"
        )));
        // SAFETY: the host adapter and PTX have the same aggregate layout and
        // one-thread operation; the policy launches exactly that participant.
        let kernel =
            unsafe { TypedKernel::from_cuda_parameters("retained_cuda", host, policy, KernelAbi::of::<Args>().params) };
        let context = CudaContext::new(0).unwrap();
        let stream = context.new_stream().unwrap();
        let mut modules = Modules::lazy(context.clone()).unwrap();
        let mut other = Modules::lazy(context.clone()).unwrap();
        let entry = modules.resolve(&module, &kernel).unwrap();
        let mut output = stream.clone_htod(&[0_u32]).unwrap();
        let (address, guard) = output.device_ptr_mut(&stream).unwrap();
        let packets = [
            Args {
                output: address,
                value: 7,
                reserved: 0,
            },
            Args {
                output: address,
                value: 11,
                reserved: 0,
            },
            Args {
                output: address,
                value: 13,
                reserved: 0,
            },
        ];
        let error = other.plan_resolved(&entry, &packets[0], &()).unwrap_err();
        assert!(std::format!("{error:#}").contains("owner mismatch"));
        // SAFETY: the packet and guard are valid on the shared context; the
        // distinct module owner must reject the handle before any submission.
        let error = unsafe { other.launch_resolved(&stream, &entry, &packets[0], &()) }.unwrap_err();
        assert!(std::format!("{error:#}").contains("owner mismatch"));
        #[cfg(feature = "fastrace")]
        let before = crate::profiling::discovery_counters();
        modules.plan(&module, &kernel, &packets[0], &()).unwrap();
        #[cfg(feature = "fastrace")]
        {
            assert!(crate::profiling::discovery_counters().entry_resolutions > before.entry_resolutions);
        }
        #[cfg(feature = "fastrace")]
        let retained = crate::profiling::discovery_counters();
        for args in &packets {
            modules.plan_resolved(&entry, args, &()).unwrap();
            // SAFETY: all packets address the live output under its write guard.
            unsafe { modules.launch_resolved(&stream, &entry, args, &()) }.unwrap();
        }
        #[cfg(feature = "fastrace")]
        assert_eq!(crate::profiling::discovery_counters(), retained);
        drop(guard);
        assert_eq!(stream.clone_dtoh(&output).unwrap(), [13]);
        // A distinct descriptor must validate its own signature, even though
        // this native function is already cached by a valid retained handle.
        #[repr(C)]
        struct WrongArgs {
            words: [u64; 3],
        }
        unsafe extern "C" fn wrong_host(_: WrongArgs) {}
        fn wrong_policy(_: &WrongArgs, _: &(), _: &LaunchContext<'_>) -> PlanResult {
            Ok(LaunchDecision::Skip)
        }
        // SAFETY: the descriptor has a valid host field list. Its intentionally
        // incompatible device signature is only resolved, never submitted.
        let wrong = unsafe {
            TypedKernel::from_cuda_parameters(
                "retained_cuda",
                wrong_host,
                wrong_policy,
                KernelAbi::of::<WrongArgs>().params,
            )
        };
        assert!(modules.resolve(&module, &wrong).is_err());
        let image = Rc::downgrade(&entry.function.image);
        drop(modules);
        assert!(image.upgrade().is_some());
        context.bind_to_thread().unwrap();
        assert!(
            gpu::resources(entry.function.raw, context.api())
                .unwrap()
                .max_work_items_per_workgroup
                > 0
        );
        drop(entry);
        assert!(image.upgrade().is_none());
        context.check_err().unwrap();
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn module_cleanup_preserves_a_pending_wrapper_error() {
        const PTX: &str = ".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry present() { ret; }\0";
        let context = CudaContext::new(0).unwrap();
        let module = Module::new("pending_cleanup").with_variant(Variant::new(BackendKey::CUDA).with_ptx(PTX));
        let mut modules = Modules::lazy(context.clone()).unwrap();
        modules.preload(&module).unwrap();
        #[allow(clippy::unnecessary_cast, reason = "SDK-generated enums can be signed")]
        let code = sys::cudaError_enum_CUDA_ERROR_INVALID_VALUE as u32;
        context.record_err::<()>(Err(clumsy_gpu_driver::Error::Native {
            api: clumsy_gpu_driver::NativeApi::Driver(clumsy_compute::launch::Backend::Cuda),
            code,
        }));
        drop(modules);
        assert_eq!(context.check_err().unwrap_err().code(), Some(code));
        let mut reloaded = Modules::lazy(context.clone()).unwrap();
        reloaded.preload(&module).unwrap();
        context.synchronize().unwrap();
        drop(reloaded);
        context.check_err().unwrap();
    }

    #[test]
    #[should_panic(expected = "external PTX must end in NUL")]
    fn external_modules_require_the_driver_terminator() {
        let _ = Variant::new(BackendKey::CUDA).with_ptx(".version 8.0\n.target sm_70\n.address_size 64\n");
    }

    #[clumsy_compute::kernel]
    unsafe fn two_params(_: u64) {}

    #[test]
    #[ignore = "requires a CUDA device"]
    fn corrupt_derived_cubins_do_not_retry_valid_ptx() {
        let context = CudaContext::new(0).unwrap();
        let mut modules = Modules::lazy(context.clone()).unwrap();
        let bundled = Box::leak(Box::new([crate::CubinImage {
            sm: modules.state.sm,
            image: b"not a cubin\0",
        }]));
        let module = Module::new("broken_bundle").with_variant(
            Variant::new(BackendKey::CUDA)
                .with_ptx(".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry present() { ret; }\0")
                .with_cubins(bundled),
        );
        let error = modules.preload(&module).expect_err("malformed bundled ELF");
        assert!(std::format!("{error:#}").contains("is not ELF"), "{error:#}");
        assert_eq!(modules.source(&module), None);
        let compiled = compiler::Image {
            bytes: b"invalid PTX\0".to_vec(),
            cached: true,
        };
        let error = with_resolved(&module, |_, variant| {
            Loaded::<Cuda>::load_compiled(&context, module.name(), variant, Ok(compiled))
        })
        .err()
        .expect("malformed cached ELF");
        assert!(std::format!("{error:#}").contains("is not ELF"), "{error:#}");
    }

    #[test]
    #[ignore = "requires a CUDA device and ptxas"]
    fn preload_does_not_treat_a_deferred_error_as_cubin_rejection() {
        let context = CudaContext::new(0).unwrap();
        let mut modules = Modules::lazy(context.clone()).unwrap();
        let ptx = ".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry present() { ret; }\0";
        let bytes = Compiler::detect()
            .unwrap()
            .compile(ptx, modules.state.sm)
            .unwrap()
            .bytes;
        let images = Box::leak(Box::new([crate::CubinImage {
            sm: modules.state.sm,
            image: bytes.leak(),
        }]));
        let module =
            Module::new("pending_error").with_variant(Variant::new(BackendKey::CUDA).with_ptx(ptx).with_cubins(images));
        #[allow(clippy::unnecessary_cast, reason = "SDK-generated enums can be signed")]
        let code = sys::cudaError_enum_CUDA_ERROR_NO_BINARY_FOR_GPU as u32;
        context.record_err::<()>(Err(clumsy_gpu_driver::Error::Native {
            api: clumsy_gpu_driver::NativeApi::Driver(clumsy_compute::launch::Backend::Cuda),
            code,
        }));
        let error = modules.preload(&module).expect_err("previous CUDA error");
        assert_eq!(
            error.downcast_ref::<clumsy_gpu_driver::Error>().and_then(|e| e.code()),
            Some(code)
        );
        assert_eq!(modules.source(&module), None);
        modules.preload(&module).unwrap();
        assert_eq!(modules.source(&module), Some(ModuleSource::EmbeddedCubin));
    }

    #[test]
    #[ignore = "requires a CUDA device and ptxas"]
    fn supplied_entry_must_match_host_parameter_list() {
        let context = CudaContext::new(0).unwrap();
        let (major, minor) = context.gpu().compute_capability;
        let sm = major * 10 + minor;
        let ptx = ".version 8.0\n.target sm_70\n.address_size 64\n\
                   .visible .entry two_params(.param .u64 a, .param .u64 b) { ret; }\n";
        let image = Compiler::detect().unwrap().compile(ptx, sm).unwrap();
        let mut modules = Modules::with_images(
            context,
            std::vec![Image::Raw {
                module: Cow::Borrowed(BINARY.name()),
                target: Target::Sm(sm),
                bytes: Cow::Owned(image.bytes),
            }],
        )
        .unwrap();
        // Resolve only; no kernel is submitted with an incomplete parameter array.
        let error = modules
            .resources(&BINARY, &two_params::TYPED)
            .expect_err("extra parameter");
        assert!(
            std::format!("{error:#}").contains("takes more than 1 parameters"),
            "{error:#}"
        );
        use clumsy_compute::ParamAbi;
        let mut abi = KernelAbi::of::<[u64; 2]>();
        abi.params = const { &[ParamAbi::at::<u64>(0), ParamAbi::at::<u32>(8)] };
        let error = modules
            .function(&BINARY, "two_params", abi)
            .err()
            .expect("wrong second parameter size");
        assert!(
            std::format!("{error:#}").contains("parameter 1: offset 8, bytes 8"),
            "{error:#}"
        );
        abi.params = const { &[ParamAbi::at::<u64>(0), ParamAbi::at::<u64>(8)] };
        modules.function(&BINARY, "two_params", abi).unwrap();
        abi.params = const { &[ParamAbi::at::<u64>(0), ParamAbi::at::<u64>(16)] };
        assert!(
            modules.function(&BINARY, "two_params", abi).is_err(),
            "cached entry still checks parameter offsets"
        );
    }
    #[test]
    #[ignore = "requires a CUDA device and ptxas; run explicitly with --ignored"]
    fn direct_image_supplied_without_embedded_ptx_is_retained() {
        let context = CudaContext::new(0).unwrap();
        let (major, minor) = context.gpu().compute_capability;
        let sm = major * 10 + minor;
        let compiled = Compiler::detect()
            .unwrap()
            .compile(
                concat!(
                    ".version 7.0\n.target sm_70\n.address_size 64\n",
                    ".visible .entry supplied_only(.param .align 8 .b8 args[8]) { ret; }\n\0"
                ),
                sm,
            )
            .unwrap();
        let address = compiled.bytes.as_ptr();
        let module = Module::new("supplied_only");
        let image = Image::Raw {
            module: Cow::Borrowed(module.name()),
            target: Target::Sm(sm),
            bytes: Cow::Owned(compiled.bytes),
        };
        let wrong_target = Image::Raw {
            module: Cow::Borrowed(module.name()),
            target: Target::Sm(sm + 1),
            bytes: Cow::Borrowed(b"wrong target"),
        };
        let broken = Module::new("broken_supplied_only");
        let broken_bytes = b"not a cubin".to_vec();
        let broken_address = broken_bytes.as_ptr();
        let broken_image = Image::Raw {
            module: Cow::Borrowed(broken.name()),
            target: Target::Sm(sm),
            bytes: Cow::Owned(broken_bytes),
        };
        let mut modules = Modules::with_images(context, std::vec![image, wrong_target, broken_image]).unwrap();
        for _ in 0..2 {
            modules.preload(&module).unwrap();
            assert_eq!(modules.source(&module), Some(ModuleSource::SuppliedCubin));
            assert_eq!(modules.slot(&module).unwrap().native.image().as_ptr(), address);
            modules
                .function(&module, "supplied_only", KernelAbi::of::<u64>())
                .unwrap();
        }
        for _ in 0..2 {
            let error = modules.preload(&broken).unwrap_err();
            assert!(std::format!("{error:#}").contains("is not ELF"), "{error:#}");
            assert_eq!(modules.source(&broken), None);
            assert_eq!(
                modules
                    .images
                    .iter()
                    .find(|image| image.module().as_ref() == broken.name())
                    .unwrap()
                    .bytes()
                    .as_ptr(),
                broken_address,
            );
        }
        assert_eq!(modules.images.len(), 2);
        assert!(modules.state.compiler.get().is_none());
        assert_eq!(modules.external.len(), 1);
    }

    #[test]
    #[ignore = "requires a CUDA device and ptxas; run explicitly with --ignored"]
    fn direct_image_embedded_without_ptx_is_retained() {
        let context = CudaContext::new(0).unwrap();
        let (major, minor) = context.gpu().compute_capability;
        let sm = major * 10 + minor;
        let compiled = Compiler::detect()
            .unwrap()
            .compile(
                concat!(
                    ".version 7.0\n.target sm_70\n.address_size 64\n",
                    ".visible .entry embedded_only(.param .align 8 .b8 args[8]) { ret; }\n\0"
                ),
                sm,
            )
            .unwrap();
        let bytes = Box::leak(compiled.bytes.into_boxed_slice());
        let images = Box::leak(Box::new([crate::CubinImage { sm, image: bytes }]));
        let module = Module::new("embedded_only").with_variant(Variant::new(BackendKey::CUDA).with_cubins(images));
        let mut modules = Modules::lazy(context).unwrap();
        for _ in 0..2 {
            modules.preload(&module).unwrap();
            assert_eq!(modules.source(&module), Some(ModuleSource::EmbeddedCubin));
            assert_eq!(modules.slot(&module).unwrap().native.image().as_ptr(), bytes.as_ptr());
            modules
                .function(&module, "embedded_only", KernelAbi::of::<u64>())
                .unwrap();
        }
        assert!(modules.state.compiler.get().is_none());
        assert_eq!(modules.external.len(), 1);
    }

    #[test]
    #[ignore = "requires a CUDA device and ptxas; run explicitly with --ignored"]
    fn supplied_images_serve_their_exact_target_and_others_are_ignored() {
        let context = CudaContext::new(0).unwrap();
        let (major, minor) = context.gpu().compute_capability;
        let sm = major * 10 + minor;
        let compiled = Compiler::detect().unwrap().compile(ptx(&BINARY).unwrap(), sm).unwrap();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(std::format!("clumsy-cuda-images-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join(std::format!("binary.sm_{sm}.cubin")), &compiled.bytes).unwrap();
        std::fs::write(
            directory.join(std::format!("data.sm_{}.cubin", sm + 1)),
            b"not for this device",
        )
        .unwrap();
        std::fs::write(directory.join(std::format!("nn.sm_{sm}.cubin")), b"not a cubin").unwrap();
        std::fs::write(directory.join("notes.txt"), b"ignored").unwrap();
        let images = Image::from_directory(&directory).unwrap();
        std::fs::remove_dir_all(&directory).unwrap();
        assert_eq!(images.len(), 3);
        let supplied_ptr = images
            .iter()
            .find(|image| image.module().as_ref() == "binary")
            .unwrap()
            .bytes()
            .as_ptr();
        let mut modules = Modules::with_images(context, images).unwrap();
        let flat = crate::binary::exports::clumsy_add_f32_contiguous::TYPED;
        modules.function(&BINARY, flat.name(), flat.abi()).unwrap();
        assert_eq!(modules.source(&BINARY), Some(ModuleSource::SuppliedCubin));
        assert!(modules.images.iter().all(|image| image.module().as_ref() != "binary"));
        assert_eq!(modules.slot(&BINARY).unwrap().native.image().as_ptr(), supplied_ptr);
        // A wrong-SM image is ignored; the embedded artifacts serve data.
        modules
            .resources(&DATA, &crate::data::exports::clumsy_fill_u32::TYPED)
            .unwrap();
        assert!(matches!(
            modules.source(&DATA),
            Some(ModuleSource::CachedCubin | ModuleSource::CompiledPtx | ModuleSource::EmbeddedCubin)
        ));
        // A broken image for this SM is an error every time and is never consumed.
        let rotary = crate::nn::rotary::clumsy_rotary64_head256_bf16::TYPED;
        for _ in 0..2 {
            let error = modules.resources(&crate::NN, &rotary).expect_err("broken image");
            assert!(std::format!("{error:#}").contains("is not ELF"), "{error:#}");
        }
        assert_eq!(modules.source(&crate::NN), None);
        assert_eq!(modules.images.len(), 2);
    }

    #[test]
    #[ignore = "requires a CUDA device and a bundled binary cubin for its SM; run explicitly with --ignored"]
    fn bundled_cubins_load_without_compilation() {
        let context = CudaContext::new(0).unwrap();
        let (major, minor) = context.gpu().compute_capability;
        let sm = major * 10 + minor;
        assert!(
            cubins(&BINARY).iter().any(|cubin| cubin.sm == sm),
            "the bundle has no binary cubin for sm_{sm}"
        );
        let mut modules = Modules::lazy(context.clone()).unwrap();
        let flat = crate::binary::exports::clumsy_add_f32_contiguous::TYPED;
        modules.function(&BINARY, flat.name(), flat.abi()).unwrap();
        assert_eq!(modules.source(&BINARY), Some(ModuleSource::EmbeddedCubin));
        let embedded = cubins(&BINARY).iter().find(|cubin| cubin.sm == sm).unwrap();
        assert_eq!(
            modules.slot(&BINARY).unwrap().native.image().as_ptr(),
            embedded.image.as_ptr()
        );
        let image = Image::Raw {
            module: Cow::Borrowed(BINARY.name()),
            target: Target::Sm(sm),
            bytes: Cow::Borrowed(embedded.image),
        };
        let mut supplied = Modules::with_images(context.clone(), std::vec![image]).unwrap();
        supplied.function(&BINARY, flat.name(), flat.abi()).unwrap();
        assert_eq!(supplied.source(&BINARY), Some(ModuleSource::SuppliedCubin));
        assert!(supplied.images.is_empty() && supplied.state.compiler.get().is_none());
        assert_eq!(
            supplied.slot(&BINARY).unwrap().native.image().as_ptr(),
            embedded.image.as_ptr()
        );
        // The table still applies: the cubin was assembled from the embedded PTX.
        assert!(
            modules
                .function(&BINARY, flat.name(), KernelAbi::of::<[u64; 6]>())
                .is_err()
        );
        // The eager owner takes bundled cubins too, for every family that has one.
        let eager = Modules::new(context).unwrap();
        for module in MODULES {
            assert_eq!(
                eager.source(module),
                cubins(module)
                    .iter()
                    .any(|image| image.sm == sm)
                    .then_some(ModuleSource::EmbeddedCubin),
                "{} did not load from the bundle",
                module.name()
            );
        }
    }

    #[test]
    fn symbol_tables_follow_the_selected_ptx() {
        for module in MODULES {
            assert!(symbols(module).windows(2).all(|pair| pair[0].name < pair[1].name));
            let cuda_symbols = symbols(module).len();
            match ptx(module) {
                Some(ptx) => {
                    let entries = clumsy_kernels_artifact::PtxModule::parse(ptx)
                        .unwrap()
                        .entries()
                        .unwrap();
                    assert!(!entries.is_empty());
                    assert_eq!(cuda_symbols, entries.len());
                }
                None => {
                    let archived = catalogue::with_variant(module, BackendKey::CUDA, |_, variant| {
                        variant.and_then(Variant::archive).is_some()
                    });
                    if !archived {
                        assert_eq!(cuda_symbols, 0);
                    }
                }
            }
        }
    }

    #[test]
    fn archive_direct_keys_follow_exact_cubin_overrides() {
        static ARCHIVE: &[u8] = b"shared archive";
        static FIRST: &[crate::CubinImage] = &[crate::CubinImage {
            sm: 89,
            image: b"first override",
        }];
        static SECOND: &[crate::CubinImage] = &[crate::CubinImage {
            sm: 89,
            image: b"second override",
        }];
        let first = Variant::new(BackendKey::CUDA).with_archive(ARCHIVE).with_cubins(FIRST);
        let second = Variant::new(BackendKey::CUDA).with_archive(ARCHIVE).with_cubins(SECOND);
        assert_eq!(
            direct_key("binary", Some(&first), 89),
            Key::Image(FIRST[0].image.as_ptr() as usize)
        );
        assert_eq!(
            direct_key("binary", Some(&second), 89),
            Key::Image(SECOND[0].image.as_ptr() as usize)
        );
        assert_ne!(
            direct_key("binary", Some(&first), 89),
            direct_key("binary", Some(&second), 89)
        );
        assert_eq!(
            direct_key("binary", Some(&first), 90),
            direct_key("binary", Some(&second), 90)
        );
    }

    #[test]
    #[ignore = "requires CUDA, CLUMSY_IMAGE_STORE with older PTX, and CLUMSY_MISSING_ARCHIVE_STORE with only newer targets"]
    fn archive_absence_keeps_native_error_types() -> Result<()> {
        let context = CudaContext::new(0)?;
        let missing = std::env::var_os("CLUMSY_MISSING_ARCHIVE_STORE").context("set CLUMSY_MISSING_ARCHIVE_STORE")?;
        let mut modules =
            Modules::with_images(context.clone(), Image::from_directory(std::path::Path::new(&missing))?)?;
        for _ in 0..2 {
            let error = modules
                .preload(&BINARY)
                .expect_err("newer-only archive cannot serve this GPU");
            assert!(error.is::<crate::MissingImage>(), "{error:#}");
            assert!(format!("{error:#}").contains("PTX requires"));
        }
        let mut malformed = Modules::with_images(
            context.clone(),
            vec![Image::Archive {
                module: "binary".into(),
                backend: clumsy_kernels_artifact::Backend::Cuda,
                bytes: (&b"not zstd"[..]).into(),
            }],
        )?;
        let error = malformed.preload(&BINARY).expect_err("invalid archive");
        assert!(!error.is::<crate::MissingImage>());

        let store = std::env::var_os("CLUMSY_IMAGE_STORE").context("set CLUMSY_IMAGE_STORE")?;
        assert!(!symbols(&BINARY).is_empty(), "the test needs an embedded symbol table");
        let mut modules = Modules::with_images(context, Image::from_directory(std::path::Path::new(&store))?)?;
        let error = modules
            .function(&BINARY, "clumsy_absent_distribution_entry", KernelAbi::of::<u64>())
            .err()
            .expect("the archive does not export the probe name");
        assert!(
            matches!(
                error.downcast_ref::<crate::SymbolError>(),
                Some(crate::SymbolError::Missing { .. })
            ),
            "{error:#}"
        );
        assert_eq!(modules.source(&BINARY), Some(ModuleSource::SuppliedPtx));
        Ok(())
    }

    #[test]
    #[cfg(feature = "built-in")]
    fn symbol_tables_match_the_typed_descriptors() {
        let add = crate::binary::exports::clumsy_add_f32_contiguous::TYPED;
        for module in MODULES {
            if !in_full_catalogue(module) {
                assert!(ptx(module).is_none() && symbols(module).is_empty());
                continue;
            }
            assert!(!symbols(module).is_empty(), "{} declares no symbols", module.name());
            assert!(
                symbols(module).windows(2).all(|pair| pair[0].name < pair[1].name),
                "{} symbols are unsorted",
                module.name()
            );
            // The CUDA variant owns the metadata corresponding to its artifacts.
            assert!(symbols(module).iter().all(|symbol| symbol.parameter_bytes > 0));
        }
        let symbol = symbols(&BINARY)
            .iter()
            .find(|symbol| symbol.name == add.name())
            .unwrap();
        assert_eq!(
            (symbol.parameter_bytes, symbol.parameter_align),
            (add.parameter_size(), add.parameter_align())
        );
        check_symbol(&BINARY, add.name(), add.parameter_size(), add.parameter_align()).unwrap();
        assert!(matches!(
            check_symbol(&BINARY, add.name(), 48, 8),
            Err(SymbolError::Parameter {
                declared_bytes: 160,
                ..
            })
        ));
        // The artifact may align the parameter more strictly than the descriptor, never less.
        check_symbol(&BINARY, add.name(), add.parameter_size(), 4).unwrap();
        assert!(matches!(
            check_symbol(&BINARY, add.name(), add.parameter_size(), 16),
            Err(SymbolError::Parameter { declared_align: 8, .. })
        ));
        assert!(matches!(
            check_symbol(&DATA, add.name(), 160, 8),
            Err(SymbolError::Missing { .. })
        ));
        // Table-less modules are only checked by the driver.
        let plain = Variant::new(BackendKey::CUDA).with_ptx(".version 8.0\n.target sm_70\n.address_size 64\n\0");
        assert!(plain.symbols().is_empty());
        plain.check("plain", "anything", 1, 1).unwrap();
        assert_eq!(
            std::format!("{}", check_symbol(&DATA, add.name(), 160, 8).unwrap_err()),
            "data has no entry clumsy_add_f32_contiguous"
        );
    }

    #[test]
    #[ignore = "requires a CUDA device; run explicitly with --ignored"]
    fn lazy_modules_load_external_ptx_on_first_use_and_configure_dynamic_shared() {
        use clumsy_compute::{
            Kernel,
            launch::{
                LaunchConfig,
                LaunchError,
                PlanResult,
            },
        };
        // Probe the last 512 bytes of a real 64 KiB allocation, then store each linear index.
        let external = Module::new("test_external").with_variant(Variant::new(BackendKey::CUDA).with_ptx(concat!(
            ".version 8.0\n.target sm_70\n.address_size 64\n.extern .shared .align 16 .b8 scratch[];\n",
            ".visible .entry test_external(.param .align 8 .b8 args[16]) {\n",
            "  .reg .pred %p<2>; .reg .b32 %r<9>; .reg .b64 %rd<5>;\n",
            "  ld.param.u64 %rd1, [args]; ld.param.u32 %r1, [args+8];\n",
            "  mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ntid.x; mov.u32 %r4, %tid.x;\n",
            "  mad.lo.u32 %r5, %r2, %r3, %r4; setp.ge.u32 %p1, %r5, %r1; @%p1 bra DONE;\n",
            "  ld.param.u32 %r6, [args+12]; setp.eq.u32 %p1, %r6, 0; @%p1 bra STORE;\n",
            "  mov.u32 %r6, scratch; shl.b32 %r7, %r4, 2; add.u32 %r6, %r6, %r7; add.u32 %r6, %r6, 65024;\n",
            "  st.volatile.shared.u32 [%r6], %r5; ld.volatile.shared.u32 %r5, [%r6];\n",
            "STORE: mul.wide.u32 %rd2, %r5, 4; add.u64 %rd3, %rd1, %rd2; cvta.to.global.u64 %rd4, %rd3;\n",
            "  st.global.u32 [%rd4], %r5;\nDONE: ret; }\n\0"
        )));
        #[repr(C)]
        struct Args {
            output: u64,
            len: u32,
            shared_probe: u32,
        }
        unsafe extern "C" fn host() {}
        // One block per 128 items, requesting more dynamic shared memory than the driver default.
        fn policy(args: &Args, _: &(), _: &LaunchContext<'_>) -> PlanResult {
            Ok(LaunchDecision::Run(LaunchPlan {
                work_items: args.len.into(),
                config: LaunchConfig {
                    workgroup_count: [args.len.div_ceil(128), 1, 1],
                    workgroup_size: [128, 1, 1],
                    dynamic_shared_bytes: 64 << 10,
                    cooperative: false,
                },
            }))
        }
        let kernel: TypedKernel<Args> =
            unsafe { TypedKernel::from_raw(Kernel::new("test_external", host), Some(policy)) };
        let context = CudaContext::new(0).unwrap();
        let stream = context.new_stream().unwrap();
        let mut modules = Modules::lazy(context.clone()).unwrap();
        if modules.gpu().shared_bytes_per_workgroup_optin < 64 << 10 {
            std::eprintln!("skipped: no dynamic shared opt-in headroom");
            return;
        }
        assert!(modules.loaded.iter().all(Option::is_none));
        assert_eq!(modules.source(&external), None);
        // Resolving the symbol loads the external module; the catalogue stays untouched.
        // The driver default for a kernel without static shared memory is 48 KiB.
        assert_eq!(
            modules.resources(&external, &kernel).unwrap().max_dynamic_shared_bytes,
            48 << 10
        );
        assert!(modules.source(&external).is_some());
        assert!(modules.loaded.iter().all(Option::is_none));
        let retained = modules.resolve(&external, &kernel).unwrap();
        let len = 1000u32;
        let mut output = stream.clone_htod(&std::vec![0u32;len as usize]).unwrap();
        let (address, guard) = output.device_ptr_mut(&stream).unwrap();
        let mut args = Args {
            output: address,
            len,
            shared_probe: 1,
        };
        let error = modules.plan_resolved(&retained, &args, &()).unwrap_err();
        assert!(
            matches!(
                error.downcast_ref::<LaunchError>(),
                Some(LaunchError::InvalidGeometry(_))
            ),
            "{error:#}"
        );
        let resources = modules
            .set_max_dynamic_shared_bytes(&external, &kernel, 64 << 10)
            .unwrap();
        assert_eq!(resources.max_dynamic_shared_bytes, 64 << 10);
        assert_eq!(retained.function.resources.get().max_dynamic_shared_bytes, 64 << 10);
        modules.plan_resolved(&retained, &args, &()).unwrap();
        let decision = unsafe { modules.launch_resolved(&stream, &retained, &args, &()) }.unwrap();
        assert!(matches!(decision, LaunchDecision::Run(_)));
        drop(guard);
        let values = stream.clone_dtoh(&output).unwrap();
        assert!(values.iter().enumerate().all(|(index, value)| *value == index as u32));
        args.shared_probe = 0;
        // A cooperative plan: a grid x of zero fills with the resident count, more than
        // it is refused, the other axes must be one, and the launch goes through.
        fn cooperative(args: &Args, grid: &[u32; 3], _: &LaunchContext<'_>) -> PlanResult {
            Ok(LaunchDecision::Run(LaunchPlan {
                work_items: args.len.into(),
                config: LaunchConfig {
                    workgroup_count: *grid,
                    workgroup_size: [128, 1, 1],
                    dynamic_shared_bytes: 0,
                    cooperative: true,
                },
            }))
        }
        let resident: TypedKernel<Args, [u32; 3]> =
            unsafe { TypedKernel::from_raw(Kernel::new("test_external", host), Some(cooperative)) };
        let LaunchDecision::Run(filled) = modules.plan(&external, &resident, &args, &[0, 1, 1]).unwrap() else {
            panic!("a cooperative plan runs")
        };
        assert!(
            filled.config.cooperative
                && filled.config.workgroup_count[0] >= 1
                && filled.config.workgroup_count[1..] == [1, 1],
            "{filled:?}"
        );
        assert!(
            modules
                .plan(
                    &external,
                    &resident,
                    &args,
                    &[filled.config.workgroup_count[0] + 1, 1, 1]
                )
                .is_err()
        );
        assert!(modules.plan(&external, &resident, &args, &[1, 2, 1]).is_err());
        let (_, guard) = output.device_ptr_mut(&stream).unwrap();
        let decision = unsafe { modules.launch(&external, &stream, &resident, &args, &[1, 1, 1]) }.unwrap();
        assert!(
            matches!(decision, LaunchDecision::Run(plan) if plan.config.workgroup_count == [1, 1, 1] && plan.config.cooperative)
        );
        drop(guard);
        assert_eq!(modules.external.len(), 1);
        assert!(modules.function(&external, "missing", kernel.abi()).is_err());
        // Table-less modules keep the cached-size check on resolved entries.
        assert!(
            modules
                .function(&external, "test_external", KernelAbi::of::<[u64; 3]>())
                .is_err()
        );
    }

    #[test]
    #[ignore = "requires CUDA and selected binary/data F32 artifacts"]
    fn lazy_catalogue_slots_load_on_demand() {
        let context = CudaContext::new(0).unwrap();
        let mut modules = Modules::lazy(context).unwrap();
        // A catalogue slot fills on demand without touching its neighbours.
        let flat = crate::binary::exports::clumsy_add_f32_contiguous::TYPED;
        modules.function(&BINARY, flat.name(), flat.abi()).unwrap();
        catalogue::with_catalogue(|catalogue| {
            for module in catalogue.modules() {
                assert_eq!(
                    modules.source(module).is_some(),
                    module.name() == BINARY.name(),
                    "{}",
                    module.name()
                );
            }
        });
        assert!(matches!(
            modules.source(&BINARY),
            Some(ModuleSource::CachedCubin | ModuleSource::CompiledPtx | ModuleSource::EmbeddedCubin)
        ));
        // An entry of another family is refused, not cached as callable.
        let error = modules
            .function(&DATA, flat.name(), flat.abi())
            .err()
            .expect("another family's entry");
        assert!(
            matches!(error.downcast_ref::<SymbolError>(), Some(SymbolError::Missing { .. })),
            "{error:#}"
        );
        assert!(modules.slot(&DATA).unwrap().state.functions.is_empty());
    }
}
