//! A local initialized provider owner. Clones preserve its ordering identity.
use crate::Result;
use clumsy_kernels::{
    Module,
    backend::ErasedDevice,
};
use std::rc::Rc;

/// An independently registered execution owner. The provider owns concrete
/// resources; Tensor retains this local erased interface and its storage guards.
#[derive(Clone)]
pub struct DynamicDevice {
    device: Rc<dyn ErasedDevice>,
    arguments: Rc<str>,
}
impl DynamicDevice {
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
