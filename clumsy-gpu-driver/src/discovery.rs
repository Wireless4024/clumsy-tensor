//! Reusable discovery records. Selectors belong to the consumer; CPU and
//! other backends do not need to implement GpuBackend merely to join a listing.
use alloc::{
    format,
    string::String,
    vec::Vec,
};
use core::fmt;

/// Physical selection metadata, not an execution owner or a promise that a
/// kernel can run. Native driver discovery uses ordinal selectors (`usize`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo<S> {
    pub selector: S,
    pub name: String,
    /// Kernel-image target the driver reports for the device (`sm_89`,
    /// `gfx1201`), the name its prebuilt images are built and selected by.
    /// `None` for a device that loads no native image.
    pub target: Option<String>,
    /// Device memory capacity reported without creating a context.
    /// This is total capacity, not a live free-memory or model-fit estimate.
    pub total_memory_bytes: Option<u64>,
    /// Optional management sensor for this physical device, not an execution handle.
    pub sensor: Option<crate::GpuSensor>,
    /// Whether the driver reports the device as integrated with the host
    /// processor. Only HIP reports it; every other row says `false`.
    pub integrated: bool,
}
impl<S> DeviceInfo<S> {
    pub fn map_selector<T>(self, map: impl FnOnce(S) -> T) -> DeviceInfo<T> {
        DeviceInfo {
            selector: map(self.selector),
            name: self.name,
            target: self.target,
            total_memory_bytes: self.total_memory_bytes,
            sensor: self.sensor,
            integrated: self.integrated,
        }
    }
}
/// Tab-separated: selector and name, then the target and `integrated` where
/// the driver reports them.
impl<S: fmt::Display> fmt::Display for DeviceInfo<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}\t{}", self.selector, self.name)?;
        if let Some(target) = &self.target {
            write!(f, "\t{target}")?;
        }
        if self.integrated {
            f.write_str("\tintegrated")?;
        }
        Ok(())
    }
}
/// Successful backends are retained when another backend fails. An empty
/// successful result is not an error; the caller chooses backend order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceListing<S> {
    pub devices: Vec<DeviceInfo<S>>,
    pub unavailable: Vec<(&'static str, String)>,
}
impl<S> Default for DeviceListing<S> {
    fn default() -> Self {
        Self {
            devices: Vec::new(),
            unavailable: Vec::new(),
        }
    }
}
impl<S> DeviceListing<S> {
    pub fn append<E: fmt::Display>(
        &mut self,
        backend: &'static str,
        result: core::result::Result<Vec<DeviceInfo<S>>, E>,
    ) {
        match result {
            Ok(mut devices) => self.devices.append(&mut devices),
            Err(error) => self.unavailable.push((backend, format!("{error:#}"))),
        }
    }
}
impl<S: fmt::Display> fmt::Display for DeviceListing<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Available clumsy devices:")?;
        for device in &self.devices {
            writeln!(f, "  {device}")?;
        }
        for (backend, error) in &self.unavailable {
            writeln!(f, "  {backend}\tunavailable: {error}")?;
        }
        Ok(())
    }
}
