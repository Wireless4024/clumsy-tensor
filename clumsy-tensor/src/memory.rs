//! Retained storage accounting and preflight for additional allocations. Requirements are
//! kept by execution owner, then checked together by shared memory domain.
//! A check is a snapshot, not a reservation: retain allocation error handling,
//! serialize competing admissions, and include any separately known workspace
//! or headroom requirements. CPU availability is unmeasured by default.
use crate::{
    Device,
    DeviceMemory,
    DeviceSelector,
    Result,
    Tensor,
};
use anyhow::Context;
pub use clumsy_gpu_driver::{
    AllocationKind,
    AllocationPoolMemory,
};
#[cfg(feature = "dynamic")]
pub use clumsy_kernels::backend::AllocationPressure;

/// A typed preflight shortage or a recoverable provider allocation failure.
/// Device loss, shader errors and invalid requests must not trigger eviction.
pub fn is_memory_pressure(error: &anyhow::Error) -> bool {
    #[cfg(feature = "dynamic")]
    if error.is::<AllocationPressure>() {
        return true;
    }
    error.is::<MemoryShortfall>()
}

/// Count distinct root allocations retained by these tensors, including
/// backing outside a view or nested storage region. Clones count once;
/// independent copies count twice. This is not a sum of logical view sizes.
pub fn retained_bytes<'a>(values: impl IntoIterator<Item = &'a Tensor>) -> Result<u64> {
    let mut owners = std::collections::HashSet::new();
    let mut bytes = 0u64;
    for value in values {
        let storage = value.storage();
        if owners.insert(storage.allocation_identity()) {
            bytes = bytes
                .checked_add(storage.retained_bytes() as u64)
                .context("retained tensor byte extent overflow")?;
        }
    }
    Ok(bytes)
}

/// An accounting key, never an execution handle or a way to open a device.
/// Different backends are separate even if they address the same hardware.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryDomain {
    Native(DeviceSelector),
    Shared { backend: &'static str, id: u64 },
    Owner { backend: &'static str, id: usize },
}
impl MemoryDomain {
    pub fn native(self) -> Result<DeviceSelector> {
        match self {
            Self::Native(selector) => Ok(selector),
            _ => Err(crate::TensorError::UnsupportedBackend {
                operation: "native physical-device selection",
            }
            .into()),
        }
    }
}
impl std::fmt::Display for MemoryDomain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Native(selector) => write!(f, "{selector}"),
            Self::Shared { backend, id } => write!(f, "{backend}/domain/{id}"),
            Self::Owner { backend, id } => write!(f, "{backend}/owner/{id}"),
        }
    }
}

/// Detached provider execution identity and the capacity it consumes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProviderOwner {
    pub id: usize,
    pub domain: MemoryDomain,
}

/// Raw device availability and idle backing in the current allocation pool.
/// Pool credit applies only to stream-ordered allocations using that pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocationMemory {
    pub device: DeviceMemory,
    pub pool: Option<AllocationPoolMemory>,
}

/// Measured free space already excludes live backing. An explicit limit caps
/// *all declared backing* in the domain, including live IDs in an NN bundle.
/// Deduct unrelated allocations before supplying the limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Capacity {
    Unmeasured,
    Measured(AllocationMemory),
    Budget(u64),
}
impl From<Option<AllocationMemory>> for Capacity {
    fn from(snapshot: Option<AllocationMemory>) -> Self {
        snapshot.map_or(Self::Unmeasured, Self::Measured)
    }
}

impl Device {
    /// Physical selection, independent of this execution owner's stream/cache.
    /// This does not identify aliases of hardware exposed by different backends.
    /// Use [`Device::memory_domain`] for budgets that include providers.
    pub fn selector(&self) -> Result<DeviceSelector> {
        self.memory_domain().native()
    }
    pub fn memory_domain(&self) -> MemoryDomain {
        match self {
            Self::Cpu => MemoryDomain::Native(DeviceSelector::Cpu),
            #[cfg(feature = "cuda")]
            Self::Cuda(device) => MemoryDomain::Native(DeviceSelector::Cuda(device.ordinal())),
            #[cfg(feature = "hip")]
            Self::Hip(device) => MemoryDomain::Native(DeviceSelector::Hip(device.ordinal())),
            #[cfg(feature = "dynamic")]
            Self::Dynamic(device) => device.memory_owner().domain,
        }
    }
    /// A process-local identifier, retained even when a plan does not retain
    /// the initialized provider. Clones share this ID, fresh opens never do.
    pub fn provider_owner(&self) -> Option<ProviderOwner> {
        match self {
            #[cfg(feature = "dynamic")]
            Self::Dynamic(device) => Some(device.memory_owner()),
            _ => None,
        }
    }
    /// Ordinary native allocation policy; CPU has no native memory pool.
    pub fn allocation_kind(&self) -> Option<AllocationKind> {
        match self {
            Self::Cpu => None,
            #[cfg(feature = "cuda")]
            Self::Cuda(device) => Some(device.context().capabilities().allocation),
            #[cfg(feature = "hip")]
            Self::Hip(device) => Some(device.context().capabilities().allocation),
            #[cfg(feature = "dynamic")]
            Self::Dynamic(_) => None,
        }
    }
    /// Take this CUDA or HIP owner's high-water mark in live allocation bytes.
    /// The next interval starts at the current live total, including retained
    /// caches. This counts requested backing, not driver reserves or other
    /// owners' VRAM. It does not synchronize. CPU and providers return `None`.
    pub fn take_allocation_peak(&self) -> Option<usize> {
        match self {
            Self::Cpu => None,
            #[cfg(feature = "cuda")]
            Self::Cuda(owner) => Some(owner.context().take_allocation_peak()),
            #[cfg(feature = "hip")]
            Self::Hip(owner) => Some(owner.context().take_allocation_peak()),
            #[cfg(feature = "dynamic")]
            Self::Dynamic(_) => None,
        }
    }
    /// Query raw availability and the actual allocation pool without waiting for
    /// pending frees, trimming caches, or changing allocator policy. Pool and OS
    /// counters are not atomic; other threads/processes may change them at any time.
    pub fn allocation_memory(&self) -> Result<Option<AllocationMemory>> {
        let Some(device) = self.memory_info()? else {
            return Ok(None);
        };
        let pool = match self {
            Self::Cpu => None,
            #[cfg(feature = "cuda")]
            Self::Cuda(owner) => owner.context().allocation_pool_memory()?,
            #[cfg(feature = "hip")]
            Self::Hip(owner) => owner.context().allocation_pool_memory()?,
            #[cfg(feature = "dynamic")]
            Self::Dynamic(_) => None,
        };
        Ok(Some(AllocationMemory { device, pool }))
    }
}

/// Additional backing needed on an execution owner. Already-live allocations
/// are reflected in availability and must not be added again.
#[derive(Clone, Debug)]
pub struct MemoryRequirement {
    pub device: Device,
    pub bytes: u64,
}

/// Weight, state and caller-owned requirements can be combined before any of
/// them allocate. This retains devices but does not acquire numerical backing.
#[derive(Clone, Debug, Default)]
pub struct MemoryRequirements {
    entries: Vec<MemoryRequirement>,
    bytes: u64,
}
impl MemoryRequirements {
    pub fn entries(&self) -> &[MemoryRequirement] {
        &self.entries
    }
    pub fn total_bytes(&self) -> u64 {
        self.bytes
    }

    /// Add a physical allocation extent or explicit caller headroom. Arithmetic
    /// is checked even when device availability cannot be measured.
    pub fn add(&mut self, device: &Device, bytes: u64) -> Result<()> {
        let total = self.bytes.checked_add(bytes).context("memory requirement overflow")?;
        if bytes != 0 {
            if let Some(entry) = self.entries.iter_mut().find(|entry| entry.device.same_device(device)) {
                entry.bytes = entry.bytes.checked_add(bytes).context("memory requirement overflow")?;
            } else {
                self.entries.push(MemoryRequirement {
                    device: device.clone(),
                    bytes,
                });
            }
        }
        self.bytes = total;
        Ok(())
    }
    pub fn extend(&mut self, other: &Self) -> Result<()> {
        self.bytes
            .checked_add(other.bytes)
            .context("memory requirement overflow")?;
        for entry in &other.entries {
            self.add(&entry.device, entry.bytes)?;
        }
        Ok(())
    }

    /// Check each memory domain once, combining all execution owners and
    /// crediting its current native pool once. Unknown availability is reported
    /// explicitly; it does not reject otherwise valid workloads.
    pub fn preflight(&self) -> Result<MemoryReport> {
        self.preflight_with(Device::allocation_memory)
    }

    /// Use a caller-supplied availability provider, for example a host-memory
    /// policy or a deterministic capacity snapshot. The provider is called once
    /// per domain, on a stream-ordered owner if any requirement uses one.
    /// Supplied pool credit must describe that owner's actual allocation pool.
    pub fn preflight_with<C: Into<Capacity>>(
        &self,
        mut availability: impl FnMut(&Device) -> Result<C>,
    ) -> Result<MemoryReport> {
        let mut groups: Vec<(MemoryDomain, &Device, u64, u64)> = Vec::new();
        for entry in &self.entries {
            let selector = entry.device.memory_domain();
            let pooled = entry.device.allocation_kind() == Some(AllocationKind::StreamOrdered);
            if let Some((_, owner, required, pool_required)) =
                groups.iter_mut().find(|(device, _, _, _)| *device == selector)
            {
                *required = required
                    .checked_add(entry.bytes)
                    .context("device requirement overflow")?;
                if pooled {
                    *pool_required = pool_required
                        .checked_add(entry.bytes)
                        .context("pool requirement overflow")?;
                    *owner = &entry.device;
                }
            } else {
                groups.push((
                    selector,
                    &entry.device,
                    entry.bytes,
                    if pooled { entry.bytes } else { 0 },
                ));
            }
        }
        let mut report = MemoryReport::default();
        for (selector, owner, required, pool_required) in groups {
            report.devices.push(DeviceMemoryReport::evaluate(
                selector,
                required,
                pool_required,
                0,
                availability(owner)?.into(),
            )?);
        }
        if report
            .devices
            .iter()
            .any(|device| device.shortfall_bytes.is_some_and(|bytes| bytes > 0))
        {
            return Err(MemoryShortfall { report }.into());
        }
        Ok(report)
    }
}

/// One domain's snapshot. `None` shortfall means unmeasured, not a verified fit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceMemoryReport {
    pub device: MemoryDomain,
    pub required_bytes: u64,
    pub capacity: Capacity,
    pub pool_credit_bytes: u64,
    pub shortfall_bytes: Option<u64>,
}
impl DeviceMemoryReport {
    /// Aggregate all simultaneous owners first. `required_bytes` includes any
    /// headroom but excludes `live_bytes`. Only native pooled demand can spend
    /// idle backing, and only against a measured snapshot, never a policy limit.
    pub fn evaluate(
        device: MemoryDomain,
        required_bytes: u64,
        pooled_bytes: u64,
        live_bytes: u64,
        capacity: Capacity,
    ) -> Result<Self> {
        anyhow::ensure!(pooled_bytes <= required_bytes, "pooled demand exceeds total demand");
        anyhow::ensure!(
            pooled_bytes == 0
                || matches!(
                    device,
                    MemoryDomain::Native(DeviceSelector::Cuda(_) | DeviceSelector::Hip(_))
                ),
            "only native GPUs can use a native pool"
        );
        let total = required_bytes
            .checked_add(live_bytes)
            .context("total memory demand overflow")?;
        let mut pool_credit_bytes = 0;
        let shortfall_bytes = match capacity {
            Capacity::Unmeasured => None,
            Capacity::Budget(limit) => Some(total.saturating_sub(limit)),
            Capacity::Measured(snapshot) => {
                let DeviceMemory {
                    free_bytes,
                    total_bytes,
                } = snapshot.device;
                pool_credit_bytes = snapshot
                    .pool
                    .map_or(0, AllocationPoolMemory::reusable_bytes)
                    .min(pooled_bytes)
                    .min(total_bytes.saturating_sub(free_bytes));
                Some((required_bytes - pool_credit_bytes).saturating_sub(free_bytes.min(total_bytes)))
            }
        };
        Ok(Self {
            device,
            required_bytes,
            capacity,
            pool_credit_bytes,
            shortfall_bytes,
        })
    }
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryReport {
    pub devices: Vec<DeviceMemoryReport>,
}
impl MemoryReport {
    /// All declared demand fits a snapshot or explicit budget. Not a reservation.
    pub fn verified_fit(&self) -> bool {
        self.devices.iter().all(|device| device.shortfall_bytes == Some(0))
    }
}
#[derive(Clone, Debug)]
pub struct MemoryShortfall {
    pub report: MemoryReport,
}
impl std::fmt::Display for MemoryShortfall {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("memory preflight failed")?;
        for device in &self.report.devices {
            if let Some(shortfall) = device.shortfall_bytes.filter(|bytes| *bytes > 0) {
                write!(
                    f,
                    "; {} needs {} additional bytes",
                    device.device, device.required_bytes
                )?;
                match device.capacity {
                    Capacity::Budget(limit) => write!(f, ", budget {limit}")?,
                    Capacity::Measured(snapshot) => write!(
                        f,
                        ", free {}, usable pool credit {}",
                        snapshot.device.free_bytes, device.pool_credit_bytes
                    )?,
                    Capacity::Unmeasured => {}
                }
                write!(f, ", shortfall {shortfall}")?;
            }
        }
        Ok(())
    }
}
impl std::error::Error for MemoryShortfall {}
#[cfg(test)]
mod tests {
    use super::*;
    fn snapshot(free: u64, idle: u64) -> AllocationMemory {
        AllocationMemory {
            device: DeviceMemory {
                free_bytes: free,
                total_bytes: 100,
            },
            pool: Some(AllocationPoolMemory {
                reserved_bytes: idle + 10,
                used_bytes: 10,
            }),
        }
    }
    #[cfg(feature = "dynamic")]
    #[test]
    fn recovery_requires_typed_allocation_pressure() {
        let pressure = AllocationPressure {
            backend: clumsy_kernels::BackendKey::WGPU,
        };
        assert!(!is_memory_pressure(&anyhow::Error::msg(pressure.to_string())));
        assert!(is_memory_pressure(&anyhow::anyhow!("allocator").context(pressure)));
    }
    #[test]
    fn exact_fit_shortfall_and_unmeasured_capacity() -> Result<()> {
        let mut requirements = MemoryRequirements::default();
        requirements.add(&Device::Cpu, 60)?;
        let unknown = requirements.preflight()?;
        assert_eq!(unknown.devices[0].shortfall_bytes, None);
        assert!(!unknown.verified_fit());
        let fit = requirements.preflight_with(|_| Ok(Some(snapshot(60, 0))))?;
        assert_eq!(fit.devices[0].shortfall_bytes, Some(0));
        assert!(fit.verified_fit());
        let error = requirements.preflight_with(|_| Ok(Some(snapshot(59, 0)))).unwrap_err();
        assert!(is_memory_pressure(&error));
        assert_eq!(
            error.downcast_ref::<MemoryShortfall>().unwrap().report.devices[0].shortfall_bytes,
            Some(1)
        );
        Ok(())
    }
    #[test]
    fn pooled_credit_is_shared_and_not_available_to_synchronous_demand() {
        let evaluate = |device, required, pooled, snapshot: Option<AllocationMemory>| {
            DeviceMemoryReport::evaluate(MemoryDomain::Native(device), required, pooled, 0, snapshot.into()).unwrap()
        };
        let report = evaluate(DeviceSelector::Cuda(0), 100, 100, Some(snapshot(30, 60)));
        assert_eq!(report.shortfall_bytes, Some(10));
        let mixed = evaluate(DeviceSelector::Hip(0), 100, 20, Some(snapshot(30, 60)));
        assert_eq!(mixed.pool_credit_bytes, 20);
        assert_eq!(mixed.shortfall_bytes, Some(50));
        let racing = AllocationMemory {
            pool: Some(AllocationPoolMemory {
                reserved_bytes: 10,
                used_bytes: 20,
            }),
            ..snapshot(50, 0)
        };
        assert_eq!(
            evaluate(DeviceSelector::Cuda(0), 51, 51, Some(racing)).shortfall_bytes,
            Some(1)
        );
    }
    #[test]
    fn combining_requirements_checks_overflow_before_mutating() -> Result<()> {
        let mut first = MemoryRequirements::default();
        first.add(&Device::Cpu, u64::MAX)?;
        let mut second = MemoryRequirements::default();
        second.add(&Device::Cpu, 1)?;
        assert!(first.extend(&second).is_err());
        assert_eq!(first.total_bytes(), u64::MAX);
        assert!(first.add(&Device::Cpu, 1).is_err());
        assert_eq!(first.entries()[0].bytes, u64::MAX);
        Ok(())
    }
}
