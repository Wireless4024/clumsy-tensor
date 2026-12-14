//! Detached physical backing and mutually exclusive execution phases.
//!
//! Bundles contain geometry, not execution owners. A backing ID denotes an
//! actual shared allocation within one bundle; equal names or sizes do not
//! establish sharing. Compose components before applying native-pool credit.
//! Checks are snapshots, not reservations. The caller serializes transitions,
//! retains cleanup ownership, and rechecks after release and before allocation.
use crate::{
    Device,
    Result,
    memory,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_tensor::DeviceSelector;
use serde::{
    Deserialize,
    Serialize,
};
use std::collections::BTreeSet;

/// Limits cover declared managed backing, not process RSS or driver overhead.
/// Pinned host backing is included in `host_bytes` and constrained separately.
/// Headroom reserves raw device capacity in addition to declared allocations.
#[derive(Clone, Copy, Debug, Default, Serialize, PartialEq, Eq)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "schema", schemars(default, deny_unknown_fields))]
pub struct MemoryPolicy {
    #[cfg_attr(feature = "schema", schemars(range(max = isize::MAX as u64), extend("x-unit" = "bytes")))]
    pub host_bytes: Option<u64>,
    #[cfg_attr(feature = "schema", schemars(range(max = isize::MAX as u64), extend("x-unit" = "bytes")))]
    pub pinned_bytes: Option<u64>,
    #[cfg_attr(feature = "schema", schemars(range(max = isize::MAX as u64), extend("x-unit" = "bytes")))]
    pub device_headroom_bytes: u64,
}
impl<'de> Deserialize<'de> for MemoryPolicy {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[derive(Default, Deserialize)]
        #[serde(default, deny_unknown_fields)]
        struct Fields {
            host_bytes: Option<u64>,
            pinned_bytes: Option<u64>,
            device_headroom_bytes: u64,
        }
        struct Object;
        impl<'de> serde::de::Visitor<'de> for Object {
            type Value = MemoryPolicy;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a memory policy object")
            }
            fn visit_map<M: serde::de::MapAccess<'de>>(self, map: M) -> std::result::Result<Self::Value, M::Error> {
                let fields = Fields::deserialize(serde::de::value::MapAccessDeserializer::new(map))?;
                Ok(MemoryPolicy {
                    host_bytes: fields.host_bytes,
                    pinned_bytes: fields.pinned_bytes,
                    device_headroom_bytes: fields.device_headroom_bytes,
                })
            }
        }
        deserializer.deserialize_map(Object)
    }
}
impl MemoryPolicy {
    pub fn validate(self) -> Result<()> {
        ensure!(
            [self.host_bytes, self.pinned_bytes, Some(self.device_headroom_bytes)]
                .into_iter()
                .flatten()
                .all(|bytes| bytes <= isize::MAX as u64),
            "memory policy exceeds addressable byte extent"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Arena {
    Device {
        #[serde(serialize_with = "serialize_device")]
        device: DeviceSelector,
        pooled: bool,
    },
    Host {
        pinned: bool,
    },
}
fn serialize_device<S: serde::Serializer>(
    device: &DeviceSelector,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serializer.collect_str(device)
}
impl Arena {
    /// Native physical-device accounting. Dynamic execution owners cannot be
    /// assigned a native arena without a provider-specific capacity contract.
    pub fn on(device: &Device) -> Result<Self> {
        Ok(Self::Device {
            device: device.selector()?,
            pooled: device.allocation_kind() == Some(memory::AllocationKind::StreamOrdered),
        })
    }
}

/// Physical storage facts, including mixed dense/encoded members of a block.
#[derive(Clone, Debug, Serialize)]
pub struct Member {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: crate::DType,
    pub encoding: Option<clumsy_tensor::QuantizedFormat>,
    pub payload_bytes: u64,
}
#[derive(Clone, Debug, Serialize)]
pub struct Backing {
    pub name: String,
    pub arena: Arena,
    pub bytes: u64,
    pub members: Vec<Member>,
    /// Capacity kept available for bounded work; listing this in `live` does
    /// not claim an allocation or provide allocator credit.
    pub reservation: bool,
}
#[derive(Clone, Debug, Serialize)]
pub struct Component {
    pub name: String,
    pub backings: Vec<usize>,
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct Bundle {
    pub backings: Vec<Backing>,
    pub components: Vec<Component>,
}
#[derive(Clone, Debug, Serialize)]
pub struct Phase {
    pub name: String,
    pub components: Vec<usize>,
}
impl Phase {
    pub fn new(name: impl Into<String>, components: impl IntoIterator<Item = usize>) -> Self {
        Self {
            name: name.into(),
            components: components.into_iter().collect(),
        }
    }
}

impl Bundle {
    pub fn backing(&mut self, name: impl Into<String>, arena: Arena, bytes: u64) -> usize {
        let id = self.backings.len();
        self.backings.push(Backing {
            name: name.into(),
            arena,
            bytes,
            members: Vec::new(),
            reservation: false,
        });
        id
    }
    pub fn reserve(&mut self, name: impl Into<String>, arena: Arena, bytes: u64) -> usize {
        let id = self.backing(name, arena, bytes);
        self.backings[id].reservation = true;
        id
    }
    pub fn component(&mut self, name: impl Into<String>, backings: impl IntoIterator<Item = usize>) -> Result<usize> {
        let name = name.into();
        ensure!(
            !name.is_empty() && !self.components.iter().any(|component| component.name == name),
            "empty or duplicate component name {name:?}"
        );
        let backings: Vec<_> = backings.into_iter().collect();
        ensure!(
            backings.iter().all(|&id| id < self.backings.len()),
            "unknown component backing"
        );
        let id = self.components.len();
        self.components.push(Component { name, backings });
        Ok(id)
    }
    pub fn all_components(&self) -> std::ops::Range<usize> {
        0..self.components.len()
    }
    pub fn all_backings(&self) -> std::ops::Range<usize> {
        0..self.backings.len()
    }

    /// Append an independent bundle. IDs are remapped; names never imply shared
    /// allocations across bundles. Reuse IDs within one bundle for true sharing.
    pub fn append(&mut self, prefix: &str, other: &Self) -> Result<Vec<usize>> {
        other.validate()?;
        let offset = self.backings.len();
        offset
            .checked_add(other.backings.len())
            .context("backing ID overflow")?;
        let names: Vec<_> = other.components.iter().map(|c| format!("{prefix}{}", c.name)).collect();
        ensure!(
            names
                .iter()
                .all(|name| !self.components.iter().any(|c| &c.name == name)),
            "duplicate appended component"
        );
        let first = self.components.len();
        self.backings.extend(other.backings.iter().cloned().map(|mut backing| {
            backing.name = format!("{prefix}{}", backing.name);
            backing
        }));
        self.components
            .extend(other.components.iter().zip(names).map(|(component, name)| Component {
                name,
                backings: component.backings.iter().map(|id| offset + id).collect(),
            }));
        Ok((first..self.components.len()).collect())
    }
    fn validate(&self) -> Result<()> {
        let mut names = BTreeSet::new();
        for component in &self.components {
            ensure!(
                !component.name.is_empty() && names.insert(&component.name),
                "empty or duplicate component name"
            );
            ensure!(
                component.backings.iter().all(|&id| id < self.backings.len()),
                "unknown component backing"
            );
        }
        for backing in &self.backings {
            ensure!(
                !matches!(
                    backing.arena,
                    Arena::Device {
                        device: DeviceSelector::Cpu,
                        pooled: true
                    }
                ),
                "CPU backing cannot use a native pool"
            );
        }
        Ok(())
    }

    /// Check every phase against the same captured availability per device.
    /// `live` contains backing IDs still owned now. They do not need a second
    /// allocation, and remain charged to the host cap even if a phase omits
    /// them. Clear retired IDs only after their completed teardown boundary.
    /// Detached plans conservatively omit idle execution-owner TensorPool reuse;
    /// native-pool credit is applied once per physical device and phase.
    pub fn evaluate(
        &self,
        phases: &[Phase],
        live: &[usize],
        policy: MemoryPolicy,
        mut availability: impl FnMut(DeviceSelector) -> Result<Option<memory::AllocationMemory>>,
    ) -> Result<Report> {
        policy.validate()?;
        self.validate()?;
        ensure!(!phases.is_empty(), "resource plan has no phases");
        ensure!(live.iter().all(|&id| id < self.backings.len()), "unknown live backing");
        let live: BTreeSet<_> = live.iter().copied().collect();
        let mut snapshots = Vec::<(DeviceSelector, Option<memory::AllocationMemory>)>::new();
        let mut report = Report {
            policy,
            accepted: true,
            phases: Vec::new(),
            peaks: Vec::new(),
            peak_host_bytes: 0,
            peak_pinned_bytes: 0,
        };
        for phase in phases {
            let mut desired = BTreeSet::new();
            for &id in &phase.components {
                let component = self.components.get(id).context("unknown phase component")?;
                desired.extend(component.backings.iter().copied());
            }
            let mut host = 0u64;
            let mut pinned = 0u64;
            let mut additional_host = 0u64;
            let mut devices = Vec::<(DeviceSelector, u64, u64, u64)>::new();
            for &id in desired.union(&live) {
                let backing = &self.backings[id];
                let additional = if live.contains(&id) && !backing.reservation {
                    0
                } else {
                    backing.bytes
                };
                match backing.arena {
                    Arena::Host { pinned: is_pinned } => {
                        add(&mut host, backing.bytes)?;
                        add(&mut additional_host, additional)?;
                        if is_pinned {
                            add(&mut pinned, backing.bytes)?;
                        }
                    }
                    Arena::Device { device, pooled } => {
                        if device == DeviceSelector::Cpu {
                            add(&mut host, backing.bytes)?;
                            add(&mut additional_host, additional)?;
                        }
                        let index = devices.iter().position(|entry| entry.0 == device).unwrap_or_else(|| {
                            devices.push((device, 0, 0, 0));
                            devices.len() - 1
                        });
                        let (_, total, required, pool_required) = &mut devices[index];
                        add(total, backing.bytes)?;
                        add(required, additional)?;
                        if pooled {
                            add(pool_required, additional)?;
                        }
                    }
                }
            }
            let mut checked = PhaseReport {
                name: phase.name.clone(),
                devices: Vec::new(),
                host_bytes: host,
                pinned_bytes: pinned,
                additional_host_bytes: additional_host,
                host_shortfall_bytes: policy.host_bytes.map(|limit| host.saturating_sub(limit)),
                pinned_shortfall_bytes: policy.pinned_bytes.map(|limit| pinned.saturating_sub(limit)),
            };
            for (device, total, mut required, pooled) in devices {
                if device != DeviceSelector::Cpu {
                    add(&mut required, policy.device_headroom_bytes)?;
                }
                let snapshot = match snapshots.iter().find(|entry| entry.0 == device) {
                    Some(entry) => entry.1,
                    None => {
                        let value = availability(device)?;
                        snapshots.push((device, value));
                        value
                    }
                };
                let evaluated = memory::DeviceMemoryReport::evaluate(device, required, pooled, snapshot)?;
                let device_report = DeviceReport {
                    device: device.to_string(),
                    backing_bytes: total,
                    additional_bytes: required,
                    free_bytes: snapshot.map(|s| s.device.free_bytes),
                    total_bytes: snapshot.map(|s| s.device.total_bytes),
                    reusable_pool_bytes: snapshot.and_then(|s| s.pool).map(|p| p.reusable_bytes()),
                    pool_credit_bytes: evaluated.pool_credit_bytes,
                    shortfall_bytes: evaluated.shortfall_bytes,
                };
                if let Some(peak) = report.peaks.iter_mut().find(|p| p.device == device_report.device) {
                    peak.backing_bytes = peak.backing_bytes.max(total);
                    peak.additional_bytes = peak.additional_bytes.max(required);
                } else {
                    report.peaks.push(Peak {
                        device: device_report.device.clone(),
                        backing_bytes: total,
                        additional_bytes: required,
                    });
                }
                checked.devices.push(device_report);
            }
            report.accepted &= checked.fits();
            report.peak_host_bytes = report.peak_host_bytes.max(host);
            report.peak_pinned_bytes = report.peak_pinned_bytes.max(pinned);
            report.phases.push(checked);
        }
        Ok(report)
    }
}
fn add(total: &mut u64, bytes: u64) -> Result<()> {
    *total = total.checked_add(bytes).context("phase memory extent overflow")?;
    Ok(())
}

#[derive(Clone, Debug, Serialize)]
pub struct DeviceReport {
    pub device: String,
    pub backing_bytes: u64,
    /// Includes explicit device headroom; excludes already-live backing.
    pub additional_bytes: u64,
    pub free_bytes: Option<u64>,
    pub total_bytes: Option<u64>,
    pub reusable_pool_bytes: Option<u64>,
    pub pool_credit_bytes: u64,
    pub shortfall_bytes: Option<u64>,
}
#[derive(Clone, Debug, Serialize)]
pub struct Peak {
    pub device: String,
    pub backing_bytes: u64,
    pub additional_bytes: u64,
}
#[derive(Clone, Debug, Serialize)]
pub struct PhaseReport {
    pub name: String,
    pub devices: Vec<DeviceReport>,
    pub host_bytes: u64,
    pub pinned_bytes: u64,
    pub additional_host_bytes: u64,
    pub host_shortfall_bytes: Option<u64>,
    pub pinned_shortfall_bytes: Option<u64>,
}
impl PhaseReport {
    fn fits(&self) -> bool {
        !self.devices.iter().any(|d| d.shortfall_bytes.is_some_and(|n| n != 0))
            && !self.host_shortfall_bytes.is_some_and(|n| n != 0)
            && !self.pinned_shortfall_bytes.is_some_and(|n| n != 0)
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub policy: MemoryPolicy,
    pub accepted: bool,
    pub phases: Vec<PhaseReport>,
    pub peaks: Vec<Peak>,
    pub peak_host_bytes: u64,
    pub peak_pinned_bytes: u64,
}
impl Report {
    pub fn require(&self) -> Result<()> {
        if !self.accepted {
            return Err(Denied { report: self.clone() }.into());
        }
        Ok(())
    }
}
#[derive(Clone, Debug)]
pub struct Denied {
    pub report: Report,
}
impl std::fmt::Display for Denied {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("phase memory admission failed")?;
        for phase in &self.report.phases {
            for device in &phase.devices {
                if let Some(shortfall) = device.shortfall_bytes.filter(|n| *n != 0) {
                    write!(
                        f,
                        "; {} on {} needs {} additional bytes, shortfall {shortfall}",
                        phase.name, device.device, device.additional_bytes
                    )?;
                }
            }
            if let Some(shortfall) = phase.host_shortfall_bytes.filter(|n| *n != 0) {
                write!(
                    f,
                    "; {} host needs {} bytes, shortfall {shortfall}",
                    phase.name, phase.host_bytes
                )?;
            }
            if let Some(shortfall) = phase.pinned_shortfall_bytes.filter(|n| *n != 0) {
                write!(
                    f,
                    "; {} pinned host needs {} bytes, shortfall {shortfall}",
                    phase.name, phase.pinned_bytes
                )?;
            }
        }
        Ok(())
    }
}
impl std::error::Error for Denied {}

#[cfg(test)]
mod tests;
