use super::{
    AllocationId,
    Backend,
    BufferSpec,
    ErasedBuffer,
    ErasedDevice,
    ErasedDispatch,
    ErasedModule,
    LocalFuture,
    Operation,
    Owner,
    PrepareOptions,
    ResourceView,
    TypedResource,
    UnsupportedOperation,
};
use crate::{
    BackendId,
    BackendKey,
    Module,
    ModuleSource,
    Variant,
    catalogue,
    profiling::DeviceTiming,
};
use anyhow::{
    Result,
    ensure,
};
use std::{
    any::Any,
    boxed::Box,
    rc::Rc,
    vec::Vec,
};

/// Local initialized owner. Resource wrappers retain its concrete device, not
/// a registry lookup or reference to the descriptor that created it.
pub struct Adapter<B: Backend> {
    device: Rc<B::Device>,
    owner: Owner,
    backend: Option<BackendId>,
}
impl<B: Backend> Adapter<B> {
    pub fn new(device: B::Device) -> Self {
        Self {
            device: Rc::new(device),
            owner: Owner::new(),
            backend: catalogue::with_catalogue(|catalogue| catalogue.backend(B::KEY)),
        }
    }
    pub fn device(&self) -> &Rc<B::Device> {
        &self.device
    }

    fn allocation(&self, spec: BufferSpec) -> LocalFuture<'static, Buffer<B>> {
        let device = self.device.clone();
        let owner = self.owner.clone();
        Box::pin(async move {
            let value = B::allocate(device.clone(), spec).await?;
            let actual = B::buffer_spec(&value);
            ensure!(
                actual.bytes() == spec.bytes()
                    && actual.format() == spec.format()
                    && actual.alignment() >= spec.alignment(),
                "backend returned an incompatible buffer extent/format/alignment"
            );
            Ok(Buffer {
                value: Rc::new(value),
                _device: device,
                owner,
                allocation: AllocationId::new(),
                spec: actual,
            })
        })
    }

    fn recover(&self, view: ResourceView<'_>) -> Result<TypedResource<B::Buffer>> {
        ensure!(self.owner.same(view.buffer().owner()), "buffer owner mismatch");
        crate::profiling::resource_downcast();
        let buffer = view
            .buffer()
            .as_any()
            .downcast_ref::<Buffer<B>>()
            .ok_or_else(|| anyhow::anyhow!("buffer backend type mismatch"))?;
        ensure!(self.owner.same(&buffer.owner), "buffer owner mismatch");
        // Use the actual private wrapper metadata, not a foreign erased trait's
        // claimed extent or identity. Every range still refers to the same root.
        ensure!(
            view.offset()
                .checked_add(view.bytes())
                .is_some_and(|end| end <= buffer.spec.bytes()),
            "resource range exceeds allocation"
        );
        Ok(TypedResource {
            buffer: buffer.value.clone(),
            allocation: buffer.allocation.clone(),
            spec: buffer.spec,
            offset: view.offset(),
            bytes: view.bytes(),
            access: view.access(),
            initialization: view.initialization(),
        })
    }

    fn recover_module(&self, module: &dyn ErasedModule) -> Result<Rc<B::Module>> {
        ensure!(self.owner.same(module.owner()), "module owner mismatch");
        crate::profiling::resource_downcast();
        let module = module
            .as_any()
            .downcast_ref::<Loaded<B>>()
            .ok_or_else(|| anyhow::anyhow!("module backend type mismatch"))?;
        ensure!(self.owner.same(&module.owner), "module owner mismatch");
        Ok(module.value.clone())
    }

    fn load_variant(&self, module: &Module, variant: Option<&Variant>) -> Result<LocalFuture<'static, B::Module>> {
        let variant = variant.ok_or_else(|| B::missing_variant(module))?;
        Ok(Box::pin(B::load_module(self.device.clone(), module, variant)))
    }
}

struct Buffer<B: Backend> {
    value: Rc<B::Buffer>,
    _device: Rc<B::Device>,
    owner: Owner,
    allocation: AllocationId,
    spec: BufferSpec,
}
impl<B: Backend> ErasedBuffer for Buffer<B> {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn owner(&self) -> &Owner {
        &self.owner
    }
    fn allocation(&self) -> &AllocationId {
        &self.allocation
    }
    fn spec(&self) -> BufferSpec {
        self.spec
    }
}
struct Loaded<B: Backend> {
    value: Rc<B::Module>,
    _device: Rc<B::Device>,
    owner: Owner,
}
impl<B: Backend> ErasedModule for Loaded<B> {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn owner(&self) -> &Owner {
        &self.owner
    }
}
struct Dispatch<B: Backend> {
    // Destroy backend commands before their retained dependencies and device.
    value: B::Dispatch,
    _module: Option<Rc<B::Module>>,
    _resources: Box<[TypedResource<B::Buffer>]>,
    device: Rc<B::Device>,
    owner: Owner,
}
impl<B: Backend> ErasedDispatch for Dispatch<B> {
    fn owner(&self) -> &Owner {
        &self.owner
    }
    unsafe fn run(&mut self) -> Result<()> {
        // SAFETY: the caller renews the original grants for this repetition;
        // typed state and dependencies remain retained on this execution owner.
        unsafe { B::run(&self.device, &mut self.value) }
    }
    unsafe fn time(&mut self, repetitions: usize) -> Result<Option<DeviceTiming>> {
        // SAFETY: the same retained dependencies and grants cover the entire batch.
        unsafe { B::time(&self.device, &mut self.value, repetitions) }
    }
}
impl<B: Backend> ErasedDevice for Adapter<B> {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn owner(&self) -> &Owner {
        &self.owner
    }
    fn backend(&self) -> BackendKey {
        B::KEY
    }
    fn memory_domain(&self) -> Option<u64> {
        B::memory_domain(&self.device)
    }
    fn memory_info(&self) -> Result<Option<super::MemoryInfo>> {
        let info = B::memory_info(&self.device)?;
        if let Some(info) = info {
            ensure!(
                info.free_bytes <= info.total_bytes,
                "provider free memory exceeds total memory"
            );
        }
        Ok(info)
    }
    fn catalogue_backend(&self) -> Option<BackendId> {
        self.backend
    }
    fn supports(&self, operation: &Operation<'_>) -> Result<bool> {
        B::supports(&self.device, operation)
    }
    fn allocate(&self, spec: BufferSpec) -> LocalFuture<'static, Box<dyn ErasedBuffer>> {
        let allocation = self.allocation(spec);
        Box::pin(async move { Ok(Box::new(allocation.await?) as Box<dyn ErasedBuffer>) })
    }
    fn upload(&self, spec: BufferSpec, bytes: Vec<u8>) -> LocalFuture<'static, Box<dyn ErasedBuffer>> {
        // Validate before allocation; never expose the fresh buffer while its
        // initial transfer is pending. Cancellation follows Backend's contract.
        let allocation = self.allocation(spec);
        let device = self.device.clone();
        Box::pin(async move {
            ensure!(bytes.len() == spec.bytes(), "upload extent does not match allocation");
            let buffer = allocation.await?;
            // SAFETY: this fresh, unpublished allocation has exclusive access.
            unsafe {
                B::write(device, buffer.value.clone(), 0, bytes).await?;
            }
            Ok(Box::new(buffer) as Box<dyn ErasedBuffer>)
        })
    }
    unsafe fn write(&self, view: ResourceView<'_>, bytes: Vec<u8>) -> LocalFuture<'static, ()> {
        let resource = (|| {
            ensure!(view.access().writes(), "upload destination is not writable");
            ensure!(
                bytes.len() == view.bytes(),
                "upload extent does not match resource view"
            );
            self.recover(view)
        })();
        let device = self.device.clone();
        Box::pin(async move {
            let resource = resource?;
            // SAFETY: bounds/owner/type/role are checked; caller supplies the
            // access grant through the backend's ordering/completion boundary.
            unsafe { B::write(device, resource.buffer, resource.offset, bytes).await }
        })
    }
    unsafe fn readback(&self, view: ResourceView<'_>) -> LocalFuture<'static, Vec<u8>> {
        let resource = (|| {
            ensure!(view.access().reads(), "readback source is not readable");
            self.recover(view)
        })();
        let device = self.device.clone();
        Box::pin(async move {
            let resource = resource?;
            // SAFETY: range/owner/type/readable declaration are checked, while
            // the caller retains initialized readable access through completion.
            let bytes = unsafe {
                B::read(
                    device,
                    resource.buffer,
                    resource.offset..resource.offset + resource.bytes,
                )
                .await?
            };
            ensure!(
                bytes.len() == resource.bytes,
                "backend returned the wrong readback extent"
            );
            Ok(bytes)
        })
    }
    fn synchronize(&self) -> LocalFuture<'static, ()> {
        Box::pin(B::synchronize(self.device.clone()))
    }
    fn load_module(&self, module: &Module) -> LocalFuture<'static, Box<dyn ErasedModule>> {
        let value = match &module.source {
            ModuleSource::Direct(variants) => {
                self.load_variant(module, variants.iter().find(|variant| variant.backend() == B::KEY))
            }
            ModuleSource::Catalogue => catalogue::with_catalogue(|catalogue| {
                let variant = self.backend.and_then(|backend| {
                    catalogue
                        .module_id(module.name())
                        .and_then(|id| catalogue.variant(backend, id))
                });
                self.load_variant(module, variant)
            }),
        };
        let device = self.device.clone();
        let owner = self.owner.clone();
        Box::pin(async move {
            Ok(Box::new(Loaded::<B> {
                value: Rc::new(value?.await?),
                _device: device,
                owner,
            }) as Box<dyn ErasedModule>)
        })
    }
    unsafe fn prepare<'a>(
        &self,
        operation: Operation<'a>,
        resources: &[ResourceView<'_>],
        module: Option<&dyn ErasedModule>,
        options: PrepareOptions,
    ) -> LocalFuture<'a, Box<dyn ErasedDispatch>> {
        let recovered = (|| {
            ensure!(
                self.supports(&operation)?,
                UnsupportedOperation {
                    backend: B::KEY,
                    operation: operation.name()
                }
            );
            let module = module.map(|module| self.recover_module(module)).transpose()?;
            let resources: Box<[_]> = resources
                .iter()
                .map(|view| self.recover(*view))
                .collect::<Result<_>>()?;
            operation.validate(&resources, module.is_some())?;
            Ok((module, resources))
        })();
        let device = self.device.clone();
        let owner = self.owner.clone();
        Box::pin(async move {
            let (module, resources) = recovered?;
            // SAFETY: recovery checked owner, concrete types, extents and roles.
            // The caller supplies semantic validity and the preparation access grants.
            let value = unsafe { B::prepare(&device, &operation, &resources, module.as_ref(), options).await? };
            Ok(Box::new(Dispatch::<B> {
                value,
                _module: module,
                _resources: resources,
                device,
                owner,
            }) as Box<dyn ErasedDispatch>)
        })
    }
}
