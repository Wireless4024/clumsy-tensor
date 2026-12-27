//! A local initialized provider owner. Clones preserve its ordering identity.
use crate::Result;
use clumsy_kernels::{
    Module,
    backend::ErasedDevice,
};
use std::rc::Rc;

/// An initialized execution owner. The provider owns concrete
/// resources; Tensor retains this local erased interface and its storage guards.
#[derive(Clone)]
pub struct DynamicDevice {
    device: Rc<dyn ErasedDevice>,
    arguments: Rc<str>,
}
#[cfg(all(target_arch = "wasm32", feature = "wgpu"))]
impl super::Device {
    /// Request a browser WebGPU adapter and device on this worker's event loop.
    /// Clones share the resulting dynamic owner. No synchronous discovery or
    /// fallback to a CPU device occurs if WebGPU is unavailable.
    pub async fn webgpu() -> Result<Self> {
        Ok(Self::Dynamic(DynamicDevice {
            device: clumsy_wgpu_backend::open_browser().await?,
            arguments: Rc::from(""),
        }))
    }
}
impl DynamicDevice {
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn open(name: &str, arguments: &str) -> Result<Self> {
        let device = clumsy_kernels::backend::initialize(name, arguments)?
            .ok_or_else(|| anyhow::anyhow!("unknown dynamic backend {name:?}"))?;
        Ok(Self {
            device,
            arguments: Rc::from(arguments),
        })
    }
    /// The initialized provider interface. Resource access still requires the
    /// grants described by its unsafe methods; retaining an owner is not a grant.
    pub fn erased(&self) -> &dyn ErasedDevice {
        &*self.device
    }
    pub fn same_device(&self, other: &Self) -> bool {
        self.erased().owner().same(other.erased().owner())
    }
    pub(crate) fn memory_owner(&self) -> crate::memory::ProviderOwner {
        use crate::memory::{
            MemoryDomain,
            ProviderOwner,
        };
        let device = self.erased();
        let backend = device.backend().name();
        let id = device.owner().id();
        let domain = match device.memory_domain() {
            Some(id) => MemoryDomain::Shared { backend, id },
            None => MemoryDomain::Owner { backend, id },
        };
        ProviderOwner { id, domain }
    }
    /// Load this exact module description. Prepared invocations retain the
    /// result, so replay performs no module lookup. Direct modules with equal
    /// names remain independent descriptions.
    pub async fn load_module(&self, module: &Module) -> Result<Rc<dyn clumsy_kernels::backend::ErasedModule>> {
        self.erased().load_module(module).await.map(Rc::from)
    }
}
impl core::fmt::Display for DynamicDevice {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}({})", self.erased().backend(), self.arguments)
    }
}
impl core::fmt::Debug for DynamicDevice {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DynamicDevice")
            .field("backend", &self.erased().backend())
            .field("owner", self.erased().owner())
            .finish()
    }
}
