//! Native AMD code-object loading and typed HIP submission, keyed by module.
//! <https://rocm.docs.amd.com/projects/HIP/en/latest/doxygen/html/group___module.html>
use crate::{
    BackendKey,
    Hsaco,
    Module,
    Target,
    Variant,
    catalogue,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_compute::{
    KernelAbi,
    launch::{
        Gpu,
        LaunchConfig,
    },
};
#[cfg(test)]
use clumsy_compute::{
    TypedKernel,
    launch::LaunchDecision,
};
pub use clumsy_gpu_driver::sys::hip as sys;
pub use clumsy_gpu_driver::{
    Error as HipError,
    UseGuard,
    hip::{
        Buffer as HipSlice,
        Context as HipContext,
        Stream as HipStream,
        check,
    },
};
use clumsy_gpu_driver::{
    Hip,
    Module as DriverModule,
};
use clumsy_kernels_artifact::{
    Entry as ArtifactEntry,
    hsaco,
};
use std::{
    borrow::Cow,
    cell::Cell,
    collections::HashMap,
    ffi::CString,
    rc::Rc,
    string::String,
    vec::Vec,
};

mod gpu;

#[cfg(test)]
use crate::Image;
use crate::native::{
    Entry,
    Function,
    Loaded,
    Modules,
    NativeLoader,
};
#[cfg(test)]
use std::boxed::Box;

// A cooperative grid is bounded by what the driver keeps resident at once; an x of zero asks for all of it.
fn cooperative_grid(
    gpu: &Gpu,
    function: sys::hipFunction_t,
    config: LaunchConfig,
    api: &sys::Api,
) -> Result<LaunchConfig> {
    ensure!(
        config.workgroup_count[1] == 1 && config.workgroup_count[2] == 1,
        "a cooperative grid is one-dimensional"
    );
    let threads = core::ffi::c_int::try_from(config.workgroup_size.iter().product::<u32>())?;
    let mut per_multiprocessor = 0;
    // SAFETY: the caller retains the function's loaded image in the current
    // context; per_multiprocessor is a writable driver-sized integer for this query.
    unsafe {
        check(api.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
            &mut per_multiprocessor,
            function,
            threads,
            config.dynamic_shared_bytes,
        ))
    }
    .context("query the entry's HIP occupancy")?;
    let per_multiprocessor = u32::try_from(per_multiprocessor).unwrap_or(0);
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
    gfx: String,
    cooperative_launches: bool,
    // An uncaptured dispatch needs a release before GPU idle; capture replay
    // delegates this publication event to its caller.
    marker: Option<clumsy_gpu_driver::Event<Hip>>,
}
#[doc(hidden)]
pub struct ImageState {
    functions: HashMap<&'static str, Rc<Function<Hip>>>,
    subgroup_size: u32,
    target: Target,
    abi: Vec<ArtifactEntry>,
    supplied: bool,
}

fn read_image<R>(
    module: &'static str,
    target: &Target,
    gpu: Gpu,
    bytes: &[u8],
    entries: &[ArtifactEntry],
    manifest: &crate::image_fact::ManifestCache,
    read: impl FnOnce(&crate::ImageReader<'_>) -> Result<R>,
) -> Result<R> {
    let sections = |name: &str| hsaco::section(bytes, name).map_err(anyhow::Error::msg);
    let exports = |name: &core::ffi::CStr| Ok(entries.iter().any(|entry| entry.name.as_bytes() == name.to_bytes()));
    let read_manifest = || {
        manifest.read(|| {
            let record = clumsy_kernels_artifact::image_manifest(bytes, clumsy_compute::image::ImageBackend::Hip)
                .map_err(anyhow::Error::msg)?;
            if let Some(record) = &record {
                ensure!(
                    matches!(target, Target::Gfx(cpu) if cpu.as_ref() == record.cpu.as_str()),
                    "image manifest processor contradicts HSA metadata in {module}"
                );
                ensure!(
                    u32::from(record.wave) == gpu.subgroup_size,
                    "image manifest wave contradicts HSA metadata in {module}"
                );
            }
            Ok(record)
        })
    };
    let reader = crate::ImageReader {
        module,
        target,
        gpu,
        bytes,
        sections: Some(&sections),
        exports: &exports,
        manifest: &read_manifest,
    };
    reader.manifest()?;
    read(&reader)
}
impl Loaded<Hip> {
    // Validate before transferring storage; a failing image is never consumed.
    fn load_image(
        context: &Rc<HipContext>,
        name: &'static str,
        gfx: &str,
        image: &mut Cow<'static, [u8]>,
        supplied: bool,
    ) -> Result<Self> {
        let source = if supplied { "supplied" } else { "embedded" };
        let (target, entries) = hsaco::entries(image)
            .map_err(anyhow::Error::msg)
            .with_context(|| std::format!("validate {source} image {name}"))?;
        ensure!(
            hsaco::gfx(&target) == gfx,
            "{source} image {name} targets {}, not {gfx}",
            hsaco::gfx(&target)
        );
        let subgroup_size = hsaco::wavefront_size(image).map_err(anyhow::Error::msg)?;
        let target = Target::Gfx(String::from(gfx).into());
        let manifest = crate::image_fact::ManifestCache::default();
        let facts = read_image(
            name,
            &target,
            Gpu {
                subgroup_size,
                ..*context.gpu()
            },
            image,
            &entries,
            &manifest,
            crate::family_facts::hip_preflight,
        )?;
        context.bind_to_thread()?;
        // SAFETY: the selected artifact's contract supplies trusted native
        // code; its target and metadata were checked above. DriverModule retains
        // the complete image storage and binds this context before loading.
        let native = unsafe { DriverModule::load_from(context, image) }
            .with_context(|| std::format!("load {source} image {name} ({gfx}) on HIP device {}", context.ordinal()))?;
        Ok(Self {
            native: Rc::new(native),
            fingerprint: Default::default(),
            manifest,
            facts,
            state: ImageState {
                functions: HashMap::new(),
                subgroup_size,
                target,
                abi: entries,
                supplied,
            },
        })
    }
}
// External identity: the embedded image this device loads, or the module's name
// for one served only by a supplied image (whose file is named after it, so two
// same-named modules necessarily mean the same image).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
#[doc(hidden)]
pub enum Key {
    Image(usize),
    Name(String),
}

fn load_archive(
    context: &Rc<HipContext>,
    name: &'static str,
    gfx: &str,
    archive: &[u8],
    supplied: bool,
) -> Result<Loaded<Hip>> {
    let extracted = crate::native::extract_archive(
        archive,
        name,
        clumsy_kernels_artifact::Backend::Hip,
        &Target::Gfx(gfx.to_owned().into()),
    )?;
    Loaded::<Hip>::load_image(
        context,
        name,
        gfx,
        &mut Cow::Owned(extracted.bytes.into_vec()),
        supplied,
    )
}

impl NativeLoader for Hip {
    type State = State;
    type ImageState = ImageState;
    type DirectKey = Key;
    type Prepared = ();
    fn initialize(context: &Rc<HipContext>) -> Result<(State, Target)> {
        context.bind_to_thread()?;
        let gfx = context.gfx_arch().context("query the HIP device processor")?;
        let cooperative_launches = context
            .attribute(sys::hipDeviceAttribute_t_hipDeviceAttributeCooperativeLaunch)
            .context("query HIP cooperative launch support")?
            != 0;
        let target = Target::Gfx(gfx.clone().into());
        Ok((
            State {
                gfx,
                cooperative_launches,
                marker: None,
            },
            target,
        ))
    }
    fn preload_catalogue(modules: &mut Modules<Self>) -> Result<()> {
        catalogue::with_catalogue(|catalogue| {
            let backend = catalogue.backend(BackendKey::HIP);
            for module in catalogue.modules() {
                let id = catalogue.module_id(module.name()).expect("catalogue module");
                let variant = backend.and_then(|backend| catalogue.variant(backend, id));
                if modules.image(variant).is_some() || variant.and_then(Variant::archive).is_some() {
                    modules.slot_at(Some(id.index()), module.name(), variant, None)?;
                    continue;
                }
                let shipped: Vec<&str> = variant
                    .map(Variant::hsaco)
                    .unwrap_or(&[])
                    .iter()
                    .map(|image| image.gfx)
                    .collect();
                ensure!(
                    shipped.is_empty(),
                    "module {} ships AMD code objects for {shipped:?}, none for {}",
                    module.name(),
                    modules.state.gfx
                );
            }
            Ok(())
        })?;
        Ok(())
    }
    fn direct_key(state: &State, name: &'static str, variant: Option<&Variant>) -> Key {
        variant
            .and_then(|variant| variant.hsaco().iter().find(|image| image.gfx == state.gfx))
            .map_or_else(
                || {
                    variant.and_then(Variant::archive).map_or_else(
                        || Key::Name(name.into()),
                        |archive| Key::Image(archive.as_ptr() as usize),
                    )
                },
                |image| Key::Image(image.image.as_ptr() as usize),
            )
    }
    fn check_host_abi(abi: KernelAbi) -> Result<()> {
        ensure!(
            matches!(abi.params, [p] if p.offset == 0 && p.layout == abi.layout),
            "HIP expects the whole argument record as one by-value parameter"
        );
        Ok(())
    }
    fn check_submission(context: &Rc<HipContext>) -> Result<()> {
        Ok(context.check_err()?)
    }
    fn load(
        context: &Rc<HipContext>,
        state: &mut State,
        name: &'static str,
        variant: Option<&Variant>,
        supplied: Option<&mut crate::Image>,
        _: Option<()>,
    ) -> Result<Loaded<Self>> {
        if let Some(image) = supplied {
            return match image {
                crate::Image::Raw { bytes, .. } => Loaded::<Hip>::load_image(context, name, &state.gfx, bytes, true),
                crate::Image::Archive { bytes, .. } => load_archive(context, name, &state.gfx, bytes, true),
            };
        }
        if let Some(image) = variant.and_then(|variant| variant.hsaco().iter().find(|image| image.gfx == state.gfx)) {
            return Loaded::<Hip>::load_image(context, name, &state.gfx, &mut Cow::Borrowed(image.image), false);
        }
        if let Some(archive) = variant.and_then(Variant::archive) {
            return load_archive(context, name, &state.gfx, archive, false);
        }
        Err(crate::MissingImage(name, Target::Gfx(state.gfx.clone().into())).into())
    }
    fn bind_entry(
        loaded: &mut Loaded<Self>,
        module_name: &'static str,
        variant: Option<&Variant>,
        name: &'static str,
        abi: KernelAbi,
    ) -> Result<Rc<Function<Self>>> {
        let (bytes, align) = (abi.layout.size(), abi.layout.align());
        let entry = loaded
            .state
            .abi
            .binary_search_by(|entry| entry.name.as_str().cmp(name))
            .map(|index| &loaded.state.abi[index])
            .map_err(|_| crate::SymbolError::Missing {
                module: module_name,
                name,
            })?;
        ensure!(
            entry.parameter_bytes == bytes && entry.parameter_align >= align,
            "AMD image {module_name}::{name} takes {} bytes aligned {}, the descriptor has {bytes} aligned {align}",
            entry.parameter_bytes,
            entry.parameter_align
        );
        if !loaded.state.supplied {
            let variant = variant
                .filter(|variant| !variant.symbols().is_empty())
                .with_context(|| {
                    std::format!("HIP module {module_name} has no symbol table to check {name} against")
                })?;
            variant.check(module_name, name, bytes, align)?;
        }
        if let Some(function) = loaded.state.functions.get(name) {
            ensure!(
                function.abi.layout.size() == bytes,
                "cached HIP kernel {name} argument size differs"
            );
            return Ok(function.clone());
        }
        let raw = loaded
            .native
            .function(&CString::new(name)?)
            .with_context(|| std::format!("resolve AMD {module_name}::{name}"))?;
        let function = Rc::new(Function {
            raw,
            abi,
            resources: Cell::new(gpu::resources(raw, loaded.native.device().api())?),
            image: loaded.native.clone(),
            gpu: Gpu {
                subgroup_size: loaded.state.subgroup_size,
                ..*loaded.native.device().gpu()
            },
        });
        loaded.state.functions.insert(name, function.clone());
        Ok(function)
    }
    fn image_gpu(loaded: &Loaded<Self>) -> Gpu {
        Gpu {
            subgroup_size: loaded.state.subgroup_size,
            ..*loaded.native.device().gpu()
        }
    }
    fn read_fact<F: crate::ImageFact>(
        native: &DriverModule<Self>,
        state: &ImageState,
        manifest: &crate::image_fact::ManifestCache,
        module_name: &'static str,
    ) -> Result<F::Value> {
        read_image(
            module_name,
            &state.target,
            Gpu {
                subgroup_size: state.subgroup_size,
                ..*native.device().gpu()
            },
            native.image(),
            &state.abi,
            manifest,
            F::read,
        )
    }
    fn cooperative(
        context: &Rc<HipContext>,
        state: &State,
        function: &Function<Self>,
        config: LaunchConfig,
    ) -> Result<LaunchConfig> {
        let config = cooperative_grid(context.gpu(), function.raw, config, context.api())?;
        function.gpu.validate(&function.resources.get(), &config)?;
        Ok(LaunchConfig {
            cooperative: state.cooperative_launches,
            ..config
        })
    }
    unsafe fn submit<A, W>(
        context: &Rc<HipContext>,
        state: &mut State,
        stream: &Rc<HipStream>,
        entry: &Entry<Self, A, W>,
        args: &A,
        config: LaunchConfig,
    ) -> Result<()> {
        let function = &entry.function;

        crate::profiling::measure(entry.name(), || -> Result<()> {
            let mut params = clumsy_compute::kernel_params(args);
            let (grid, block, shared) = (
                config.workgroup_count,
                config.workgroup_size,
                u32::try_from(config.dynamic_shared_bytes)?,
            );
            #[cfg(feature = "fastrace")]
            let mut gpu = clumsy_gpu_driver::profiling::gpu_span(stream, "kernel", entry.name());
            let submitted = if config.cooperative {
                check(context.api().hipModuleLaunchCooperativeKernel(
                    function.raw,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    shared,
                    stream.hip_stream(),
                    params.as_mut_ptr(),
                ))
            } else {
                check(context.api().hipModuleLaunchKernel(
                    function.raw,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    shared,
                    stream.hip_stream(),
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ))
            }
            .with_context(|| std::format!("launch AMD {}::{}", entry.module_name, entry.name()));
            #[cfg(feature = "fastrace")]
            if submitted.is_err() {
                gpu.submission_failed();
            }
            submitted?;
            Ok(())
        })?;
        if !stream.is_capturing()? {
            let marker = match &mut state.marker {
                Some(marker) => marker,
                None => state
                    .marker
                    .insert(context.new_event(false).context("create the HIP dispatch marker")?),
            };
            marker
                .record(stream)
                .with_context(|| std::format!("mark AMD {}::{} as published", entry.module_name, entry.name()))?;
        }

        Ok(())
    }
}
impl Modules<Hip> {
    /// Whether occupancy-bounded cooperative plans use native cooperative submission.
    pub fn cooperative_launches(&self) -> bool {
        self.state.cooperative_launches
    }
    /// Processor reported by the device, which selects code objects.
    pub fn gfx(&self) -> &str {
        &self.state.gfx
    }
    fn image(&self, variant: Option<&Variant>) -> Option<&'static Hsaco> {
        variant?.hsaco().iter().find(|image| image.gfx == self.state.gfx)
    }
    /// Inspect the exact retained code object selected by the ordinary loader.
    pub fn inspect_image<R>(&mut self, module: &Module, inspect: impl FnOnce(&[u8]) -> R) -> Result<R> {
        Ok(inspect(self.slot(module)?.native.image()))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BINARY,
        DATA,
        SymbolError,
    };
    use clumsy_compute::launch::LaunchContext;
    fn images(module: &Module) -> &'static [Hsaco] {
        catalogue::with_variant(module, BackendKey::HIP, |_, variant| {
            variant.map(Variant::hsaco).unwrap_or(&[])
        })
    }
    fn module_index(module: &Module) -> usize {
        catalogue::with_module(module.name(), |id, _| id.index()).unwrap()
    }

    #[test]
    #[ignore = "requires HIP and CLUMSY_IMAGE_STORE containing published binary images"]
    fn published_store_supplies_the_exact_binary_image() {
        let directory = std::env::var_os("CLUMSY_IMAGE_STORE").unwrap();
        let supplied = Image::from_directory(std::path::Path::new(&directory)).unwrap();
        let context = HipContext::new(0).unwrap();
        let module = Module::new("binary");
        let mut modules = Modules::with_images(context, supplied).unwrap();
        modules
            .resources(&module, &crate::binary::exports::clumsy_add_f32_contiguous::TYPED)
            .unwrap();
        assert!(modules.slot(&module).unwrap().state.supplied);
    }

    #[test]
    #[ignore = "requires HIP and CLUMSY_MANIFEST_HSA containing the current binary fixture"]
    fn emitted_manifest_is_checked_before_load_and_shared_by_readers() {
        use crate::image_fact::ManifestRecord;
        let context = HipContext::new(0).unwrap();
        let gfx = context.gfx_arch().unwrap();
        let path = std::env::var_os("CLUMSY_MANIFEST_HSA").unwrap();
        let module = Module::new("emitted_manifest");
        let mut modules = Modules::with_images(
            context.clone(),
            std::vec![Image::Raw {
                module: Cow::Borrowed(module.name()),
                target: Target::Gfx(gfx.clone().into()),
                bytes: Cow::Owned(std::fs::read(path).unwrap()),
            }],
        )
        .unwrap();
        modules.preload(&module).unwrap();
        context.record_err::<()>(Err(HipError::Invalid("manifest reads do not bind")));
        let (manifest, address, elf) = modules.image_fact::<ManifestRecord<0>>(&module).unwrap().clone();
        assert_eq!(manifest.backend, clumsy_compute::image::ImageBackend::Hip);
        assert_eq!(manifest.cpu, gfx);
        assert_eq!(manifest.ptx, None);
        assert_eq!(
            u32::from(manifest.wave),
            modules.module_gpu(&module).unwrap().subgroup_size
        );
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
        assert!(elf);
        let second = modules.image_fact::<ManifestRecord<1>>(&module).unwrap();
        assert_eq!(second.0, manifest);
        assert_eq!(second.1, address);
        assert!(matches!(
            context.check_err(),
            Err(HipError::Invalid("manifest reads do not bind"))
        ));
        let add = crate::binary::exports::clumsy_add_f32_contiguous::TYPED;
        modules.function(&module, add.name(), add.abi()).unwrap();
        context.synchronize().unwrap();
    }

    #[test]
    #[ignore = "requires gfx1201 and CLUMSY_CAP_NN_HSA / CLUMSY_CAP_GGML_HSA containing current family images"]
    fn family_capabilities_come_from_the_loaded_image() {
        use clumsy_compute::image::{
            DenseMma,
            I8Mmq,
            MmaImplementation,
        };
        let context = HipContext::new(0).unwrap();
        let gfx = context.gfx_arch().unwrap();
        assert_eq!(gfx, "gfx1201");
        for (name, variable, mmq) in [
            ("cap_nn", "CLUMSY_CAP_NN_HSA", I8Mmq::None),
            ("cap_ggml", "CLUMSY_CAP_GGML_HSA", I8Mmq::Hip2Words),
        ] {
            let module = Module::new(name);
            let mut modules = Modules::with_images(
                context.clone(),
                std::vec![Image::Raw {
                    module: Cow::Borrowed(name),
                    target: Target::Gfx(gfx.clone().into()),
                    bytes: Cow::Owned(std::fs::read(std::env::var_os(variable).unwrap()).unwrap()),
                }],
            )
            .unwrap();
            let record = &modules
                .image_fact::<crate::image_fact::ManifestRecord<0>>(&module)
                .unwrap()
                .0;
            let dense = if mmq == I8Mmq::None {
                DenseMma {
                    f16_f32: MmaImplementation::Native,
                    bf16_f32: MmaImplementation::Native,
                    e4m3_f32: MmaImplementation::Native,
                    e5m2_f32: MmaImplementation::Native,
                    ..DenseMma::NONE
                }
            } else {
                DenseMma::NONE
            };
            assert_eq!(record.capabilities.dense, dense);
            assert_eq!(record.capabilities.mmq, mmq);
            assert_eq!(*modules.image_fact::<crate::gemm::DenseMma>(&module).unwrap(), dense);
            assert_eq!(
                *modules.image_fact::<crate::packed_ggml::NativeI8Mmq>(&module).unwrap(),
                mmq != I8Mmq::None
            );
        }
        context.synchronize().unwrap();
    }

    #[test]
    #[ignore = "requires HIP and CLUMSY_MANIFEST_BAD_HSA with malformed manifest fixtures"]
    fn invalid_manifest_precedes_binding_and_retains_supplied_storage() {
        let context = HipContext::new(0).unwrap();
        let gfx = context.gfx_arch().unwrap();
        let directory = std::path::PathBuf::from(std::env::var_os("CLUMSY_MANIFEST_BAD_HSA").unwrap());
        let add = crate::binary::exports::clumsy_add_f32_contiguous::TYPED;
        for (filename, diagnostic) in [
            ("version.hsaco", "unsupported image manifest version"),
            ("cpu.hsaco", "image manifest processor contradicts HSA metadata"),
            ("wave.hsaco", "image manifest wave contradicts HSA metadata"),
        ] {
            let bytes = std::fs::read(directory.join(filename)).unwrap();
            let address = bytes.as_ptr();
            let module = Module::new("malformed_manifest");
            let mut modules = Modules::with_images(
                context.clone(),
                std::vec![Image::Raw {
                    module: Cow::Borrowed(module.name()),
                    target: Target::Gfx(gfx.clone().into()),
                    bytes: Cow::Owned(bytes),
                }],
            )
            .unwrap();
            context.record_err::<()>(Err(HipError::Invalid("manifest preflight sentinel")));
            for _ in 0..2 {
                for resolve in [false, true] {
                    let result = if resolve {
                        modules.resolve(&module, &add).map(|_| ())
                    } else {
                        modules.preload(&module)
                    };
                    let error = result.unwrap_err();
                    assert!(
                        std::format!("{error:#}").contains(diagnostic),
                        "resolve={resolve}: {error:#}"
                    );
                    assert_eq!(modules.images.len(), 1);
                    assert_eq!(modules.images[0].bytes().as_ptr(), address);
                    assert!(modules.external.is_empty());
                }
            }
            assert!(matches!(
                context.check_err(),
                Err(HipError::Invalid("manifest preflight sentinel"))
            ));
        }
    }

    #[test]
    #[ignore = "requires HIP and CLUMSY_HIP_CAP_IMAGES containing malformed manifest capabilities"]
    fn image_fact_preflight_precedes_binding_and_preserves_supplied_storage() {
        let context = HipContext::new(0).unwrap();
        let gfx = context.gfx_arch().unwrap();
        let directory = std::path::PathBuf::from(std::env::var_os("CLUMSY_HIP_CAP_IMAGES").unwrap());
        for (filename, diagnostic) in [
            ("both-invalid.hsaco", "unknown dense MMA implementation"),
            ("mmq-invalid.hsaco", "unknown integer MMQ ABI"),
        ] {
            let bytes = std::fs::read(directory.join(filename)).unwrap();
            let address = bytes.as_ptr();
            let module = Module::new("malformed_facts");
            let mut modules = Modules::with_images(
                context.clone(),
                std::vec![Image::Raw {
                    module: Cow::Borrowed(module.name()),
                    target: Target::Gfx(gfx.clone().into()),
                    bytes: Cow::Owned(bytes),
                }],
            )
            .unwrap();
            let sentinel = HipError::Invalid("image fact preflight sentinel");
            context.record_err::<()>(Err(sentinel.clone()));
            for _ in 0..2 {
                let error = modules.preload(&module).unwrap_err();
                assert!(std::format!("{error:#}").contains(diagnostic), "{error:#}");
                assert_eq!(modules.images.len(), 1);
                assert_eq!(modules.images[0].bytes().as_ptr(), address);
                assert!(modules.external.is_empty());
            }
            assert!(matches!(
                context.check_err(),
                Err(HipError::Invalid("image fact preflight sentinel"))
            ));
        }
    }
    fn check_symbol(module: &Module, name: &'static str, bytes: usize, align: usize) -> Result<(), SymbolError> {
        catalogue::with_variant(module, BackendKey::HIP, |_, variant| {
            variant.expect("HIP variant").check(module.name(), name, bytes, align)
        })
    }
    #[test]
    #[ignore = "requires HIP and CLUMSY_KERNEL_IMAGES with a data code object for the device"]
    fn tuning_namespaces_on_one_external_image() {
        let context = HipContext::new(0).unwrap();
        let gfx = context.gfx_arch().unwrap();
        let dir = std::path::PathBuf::from(std::env::var_os("CLUMSY_KERNEL_IMAGES").unwrap());
        let bytes = std::fs::read(dir.join(std::format!("data.{gfx}.hsaco"))).unwrap();
        let images = Box::leak(Box::new([Hsaco {
            gfx: Box::leak(gfx.into_boxed_str()),
            image: bytes.leak(),
        }]));
        let mut modules = Modules::lazy(context).unwrap();
        let mut cache = |name| {
            modules
                .module_tuning(&Module::new(name).with_variant(Variant::new(BackendKey::HIP).with_hsaco(images)))
                .unwrap()
                .cache::<crate::gemm::GemmImpl>()
        };
        let a = cache("external_a");
        assert!(!Rc::ptr_eq(&a, &cache("external_b")));
        assert!(Rc::ptr_eq(&a, &cache("external_a")));
        assert_eq!(modules.external.len(), 1);
    }

    #[test]
    #[ignore = "requires HIP and CLUMSY_KERNEL_IMAGES with a binary code object for the device"]
    fn resolved_entries_preserve_selected_wave_and_retain_images() {
        use crate::binary::{
            arguments::BinaryArgs,
            exports::clumsy_add_f32_contiguous as add,
        };
        use clumsy_compute::{
            launch::PlanResult,
            ops::Add,
            raw_tensor::MapWork,
        };
        use std::sync::atomic::{
            AtomicU32,
            Ordering,
        };
        static OBSERVED_WAVE: AtomicU32 = AtomicU32::new(0);
        type Args = BinaryArgs<f32, f32, Add>;
        fn policy(args: &Args, work: &MapWork, context: &LaunchContext<'_>) -> PlanResult {
            let gpu = context.gpu;
            OBSERVED_WAVE.store(gpu.subgroup_size, Ordering::Relaxed);
            add::TYPED.plan(args, work, context)
        }
        let context = HipContext::new(0).unwrap();
        let gfx = context.gfx_arch().unwrap();
        let dir = std::path::PathBuf::from(std::env::var_os("CLUMSY_KERNEL_IMAGES").unwrap());
        let bytes = std::fs::read(dir.join(std::format!("binary.{gfx}.hsaco"))).unwrap();
        let wave = hsaco::wavefront_size(&bytes).unwrap();
        let module = Module::new("retained_hip");
        let mut modules = Modules::with_images(
            context.clone(),
            std::vec![Image::Raw {
                module: Cow::Borrowed(module.name()),
                target: Target::Gfx(gfx.into()),
                bytes: Cow::Owned(bytes),
            }],
        )
        .unwrap();
        let mut other = Modules::lazy(context.clone()).unwrap();
        // SAFETY: the original code and argument type are unchanged; this policy
        // records the selected wave and delegates every launch check unchanged.
        let kernel = unsafe { TypedKernel::from_raw(add::TYPED.code(), Some(policy)) };
        let entry = modules.resolve(&module, &kernel).unwrap();
        assert_eq!(entry.function.gpu.subgroup_size, wave);
        struct BinaryExport;
        impl crate::ImageFact for BinaryExport {
            type Value = (usize, bool);
            fn read(image: &crate::ImageReader<'_>) -> Result<Self::Value> {
                Ok((image.bytes().len(), image.has_export(c"clumsy_add_f32_contiguous")?))
            }
        }
        assert_eq!(
            *modules.image_fact::<crate::gemm::DenseMma>(&module).unwrap(),
            clumsy_compute::image::DenseMma::NONE
        );
        assert!(!*modules.image_fact::<crate::packed_ggml::NativeI8Mmq>(&module).unwrap());
        let &(image_bytes, exports_add) = modules.image_fact::<BinaryExport>(&module).unwrap();
        assert!(image_bytes > 0 && exports_add);
        let stream = context.new_stream().unwrap();
        let lhs = stream.clone_htod(&[1.0_f32, 2.0, 3.0, 4.0]).unwrap();
        let rhs = stream.clone_htod(&[4.0_f32, 3.0, 2.0, 1.0]).unwrap();
        let mut output = stream.clone_htod(&[0.0_f32; 4]).unwrap();
        let (lhs_address, lhs_guard) = lhs.device_ptr(&stream).unwrap();
        let (rhs_address, rhs_guard) = rhs.device_ptr(&stream).unwrap();
        let (output_address, output_guard) = output.device_ptr_mut(&stream).unwrap();
        let args = BinaryArgs::<f32>::new(
            lhs_address as *const f32,
            rhs_address as *const f32,
            output_address as *mut f32,
            4,
        )
        .with_parameter(Add);
        let work = MapWork::scalar(4);
        let error = other.plan_resolved(&entry, &args, &work).unwrap_err();
        assert!(std::format!("{error:#}").contains("owner mismatch"));
        // SAFETY: the buffers and guards belong to the shared context; this
        // distinct cache owner must reject the handle before submission.
        let error = unsafe { other.launch_resolved(&stream, &entry, &args, &work) }.unwrap_err();
        assert!(std::format!("{error:#}").contains("owner mismatch"));
        assert!(modules.plan_resolved(&entry, &args, &MapWork::scalar(3)).is_err());
        let mut empty_args = args;
        empty_args.len = 0;
        // SAFETY: matching empty args/work retain the valid guarded buffers and
        // skip native submission without a publication marker.
        assert_eq!(
            unsafe { modules.launch_resolved(&stream, &entry, &empty_args, &MapWork::scalar(0)) }.unwrap(),
            LaunchDecision::Skip,
        );
        assert!(modules.state.marker.is_none());
        {
            // A distinct output prevents later ordinary launches from masking a
            // replay failure. Allocate and guard everything before capture.
            let mut captured_output = stream.clone_htod(&[0.0_f32; 4]).unwrap();
            let (captured_address, captured_guard) = captured_output.device_ptr_mut(&stream).unwrap();
            let mut captured_args = args;
            captured_args.output = clumsy_compute::memory::Global::new_mut(captured_address as *mut f32);
            let mut release = context.new_event(false).unwrap();
            stream
                .begin_capture(sys::hipStreamCaptureMode_hipStreamCaptureModeThreadLocal)
                .unwrap();
            // SAFETY: the resolved entry, disjoint output, inputs and guards
            // remain live through capture, replay and the release below.
            let launched = unsafe { modules.launch_resolved(&stream, &entry, &captured_args, &work) };
            let captured = stream.end_capture();
            assert!(matches!(launched.unwrap(), LaunchDecision::Run(_)));
            let graph = captured.unwrap().instantiate().unwrap();
            assert!(modules.state.marker.is_none());
            // SAFETY: replay uses the same live guarded addresses and context.
            unsafe { graph.launch(&stream) }.unwrap();
            release.record(&stream).unwrap();
            release.synchronize().unwrap();
            drop(captured_guard);
            assert_eq!(stream.clone_dtoh(&captured_output).unwrap(), [5.0; 4]);
        }
        #[cfg(feature = "fastrace")]
        let before = crate::profiling::discovery_counters();
        modules.plan(&module, &kernel, &args, &work).unwrap();
        #[cfg(feature = "fastrace")]
        {
            assert!(crate::profiling::discovery_counters().entry_resolutions > before.entry_resolutions);
        }
        #[cfg(feature = "fastrace")]
        let retained = crate::profiling::discovery_counters();
        for _ in 0..3 {
            modules.plan_resolved(&entry, &args, &work).unwrap();
            // SAFETY: initialized inputs and disjoint output remain guarded on
            // this stream through all submissions, then readback waits.
            unsafe { modules.launch_resolved(&stream, &entry, &args, &work) }.unwrap();
        }
        #[cfg(feature = "fastrace")]
        assert_eq!(crate::profiling::discovery_counters(), retained);
        assert_eq!(OBSERVED_WAVE.load(Ordering::Relaxed), wave);
        modules
            .state
            .marker
            .as_ref()
            .expect("ordinary HIP launch records a publication marker")
            .synchronize()
            .unwrap();
        drop((lhs_guard, rhs_guard, output_guard));
        assert_eq!(stream.clone_dtoh(&output).unwrap(), [5.0; 4]);
        unsafe extern "C" fn wrong_host(_: u8) {}
        // SAFETY: the host function is erased with its real argument type. The
        // deliberately incompatible device signature is resolved, never run.
        let wrong: TypedKernel<u8> = unsafe {
            TypedKernel::from_raw(
                clumsy_compute::Kernel::new(
                    add::TYPED.name(),
                    core::mem::transmute::<unsafe extern "C" fn(u8), unsafe extern "C" fn()>(wrong_host),
                ),
                None,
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
    #[ignore = "requires a HIP device and native binary artifact"]
    fn module_cleanup_preserves_a_pending_wrapper_error() {
        let context = HipContext::new(0).unwrap();
        let modules = Modules::new(context.clone()).unwrap();
        assert!(modules.loaded[module_index(&BINARY)].is_some());
        for module in crate::MODULES {
            assert_eq!(
                modules.loaded[module_index(module)].is_some(),
                images(module).iter().any(|image| image.gfx == modules.gfx())
            );
        }
        let error = HipError::Native {
            api: clumsy_gpu_driver::NativeApi::Driver(clumsy_compute::launch::Backend::Hip),
            code: sys::hipError_t_hipErrorInvalidValue,
        };
        context.record_err::<()>(Err(error));
        drop(modules);
        assert_eq!(
            context.check_err().unwrap_err().code(),
            Some(sys::hipError_t_hipErrorInvalidValue)
        );
        let reloaded = Modules::new(context.clone()).unwrap();
        context.synchronize().unwrap();
        drop(reloaded);
        context.check_err().unwrap();
    }
    #[test]
    #[ignore = "requires a HIP device and native binary artifact"]
    fn supplied_images_serve_catalogue_and_table_less_modules_by_their_own_metadata() {
        let context = HipContext::new(0).unwrap();
        let gfx = context.gfx_arch().unwrap();
        let embedded = images(&BINARY)
            .iter()
            .find(|image| image.gfx == gfx)
            .expect("binary image for this device");
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(std::format!("clumsy-hip-images-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join(std::format!("binary.{gfx}.hsaco")), embedded.image).unwrap();
        std::fs::write(directory.join(std::format!("extra.{gfx}.hsaco")), embedded.image).unwrap();
        std::fs::write(directory.join(std::format!("broken.{gfx}.hsaco")), b"not a code object").unwrap();
        std::fs::write(directory.join("extra.gfx000.hsaco"), b"never loaded").unwrap();
        let images = Image::from_directory(&directory).unwrap();
        std::fs::remove_dir_all(&directory).unwrap();
        assert_eq!(images.len(), 4);
        let supplied_ptr = images
            .iter()
            .find(|image| image.module().as_ref() == "binary")
            .unwrap()
            .bytes()
            .as_ptr();
        let mut modules = Modules::with_images(context, images).unwrap();
        let add = crate::binary::exports::clumsy_add_f32_contiguous::TYPED;
        let binary_index = module_index(&BINARY);
        assert!(modules.loaded[binary_index].is_none());
        modules.resources(&BINARY, &add).unwrap();
        assert!(modules.loaded[binary_index].as_ref().unwrap().state.supplied);
        assert_eq!(
            modules.loaded[binary_index].as_ref().unwrap().state.subgroup_size,
            hsaco::wavefront_size(embedded.image).unwrap()
        );
        assert_eq!(
            modules.loaded[binary_index].as_ref().unwrap().native.image().as_ptr(),
            supplied_ptr
        );
        // No embedded image and no table: the supplied image's metadata is the check.
        static EXTRA: Module = Module::new("extra");
        modules.resources(&EXTRA, &add).unwrap();
        assert_eq!(modules.external.len(), 1);
        unsafe extern "C" fn host() {}
        let wrong: TypedKernel<[u8; 8]> =
            unsafe { TypedKernel::from_raw(clumsy_compute::Kernel::new(add.name(), host), None) };
        let error = modules
            .resources(&EXTRA, &wrong)
            .expect_err("a descriptor the image contradicts");
        assert!(std::format!("{error:#}").contains("takes 160 bytes"), "{error:#}");
        // A broken supplied image is an error every time, never a silent fallback.
        static BROKEN: Module = Module::new("broken");
        for _ in 0..2 {
            let error = modules.resources(&BROKEN, &add).expect_err("malformed image");
            assert!(
                std::format!("{error:#}").contains("validate supplied image broken"),
                "{error:#}"
            );
        }
        assert!(modules.resources(&DATA, &add).is_err());
        assert_eq!(
            modules.images.len(),
            2,
            "the broken and gfx000 images remain unconsumed"
        );
        let image = Image::Raw {
            module: Cow::Borrowed(EXTRA.name()),
            target: Target::Gfx(Cow::Borrowed(embedded.gfx)),
            bytes: Cow::Borrowed(embedded.image),
        };
        let mut borrowed = Modules::with_images(modules.context.clone(), std::vec![image]).unwrap();
        borrowed.resources(&EXTRA, &add).unwrap();
        assert!(borrowed.images.is_empty());
        assert_eq!(
            borrowed.external.values().next().unwrap().native.image().as_ptr(),
            embedded.image.as_ptr()
        );
    }
    #[test]
    #[ignore = "requires HIP and CLUMSY_KERNEL_IMAGES with a binary code object for the device"]
    fn embedded_image_omission_precedes_another_processors_signature() {
        use crate::{
            binary::exports::clumsy_add_f32_contiguous as add,
            data::exports::clumsy_fill_u32 as fill,
        };
        // The module table includes a fill entry from another processor, with a different ABI.
        static SYMBOLS: &[crate::Symbol] = &[
            crate::Symbol {
                name: add::TYPED.name(),
                parameter_bytes: add::TYPED.parameter_size(),
                parameter_align: add::TYPED.parameter_align(),
                cuda_params: &[],
            },
            crate::Symbol {
                name: fill::TYPED.name(),
                parameter_bytes: 1,
                parameter_align: 1,
                cuda_params: &[],
            },
        ];
        let context = HipContext::new(0).unwrap();
        let gfx = context.gfx_arch().unwrap();
        let dir = std::path::PathBuf::from(std::env::var_os("CLUMSY_KERNEL_IMAGES").unwrap());
        let bytes = std::fs::read(dir.join(std::format!("binary.{gfx}.hsaco"))).unwrap();
        // Present these real bytes as the embedded binary image, not a supplied override.
        let images = Box::leak(Box::new([Hsaco {
            gfx: Box::leak(gfx.into_boxed_str()),
            image: bytes.leak(),
        }]));
        let module = Module::new("multi_gfx")
            .with_variant(Variant::new(BackendKey::HIP).with_hsaco(images).with_symbols(SYMBOLS));
        let mut modules = Modules::lazy(context).unwrap();
        modules.resources(&module, &add::TYPED).unwrap();
        let error = modules
            .resources(&module, &fill::TYPED)
            .expect_err("fill is absent here");
        assert!(
            matches!(error.downcast_ref::<SymbolError>(), Some(SymbolError::Missing { name, .. }) if *name == fill::TYPED.name()),
            "{error:#}"
        );
        // The entry that does exist must reject a mismatched descriptor, even after caching.
        let error = modules
            .function(&module, add::TYPED.name(), KernelAbi::of::<u8>())
            .err()
            .expect("wrong add ABI");
        assert!(
            std::format!("{error:#}").contains("the descriptor has 1 aligned 1"),
            "{error:#}"
        );
    }
    #[test]
    fn code_object_metadata_matches_host_and_rejects_wrong_signatures() {
        use crate::binary::arguments::BinaryArgs;
        use crate::binary::exports::clumsy_add_f32_contiguous;
        let name = clumsy_add_f32_contiguous::TYPED.name();
        let (bytes, alignment) = (size_of::<BinaryArgs<f32>>(), align_of::<BinaryArgs<f32>>());
        for module in crate::MODULES {
            for image in images(module) {
                let (target, entries) = hsaco::entries(image.image).unwrap();
                assert_eq!(hsaco::gfx(&target), image.gfx);
                for entry in entries {
                    catalogue::with_variant(module, BackendKey::HIP, |_, variant| {
                        let variant = variant.expect("HIP variant");
                        variant
                            .check(
                                module.name(),
                                variant.symbol(&entry.name).unwrap().name,
                                entry.parameter_bytes,
                                entry.parameter_align,
                            )
                            .unwrap();
                    });
                }
            }
        }
        if images(&BINARY).is_empty() {
            return;
        }
        check_symbol(&BINARY, name, bytes, alignment).unwrap();
        assert!(matches!(
            check_symbol(&BINARY, name, bytes - 8, alignment),
            Err(SymbolError::Parameter { .. })
        ));
        assert!(matches!(
            check_symbol(&BINARY, name, bytes, 1usize << 20),
            Err(SymbolError::Parameter { .. })
        ));
        assert!(matches!(
            check_symbol(&BINARY, "missing_binary", bytes, alignment),
            Err(SymbolError::Missing { .. })
        ));
    }
}
