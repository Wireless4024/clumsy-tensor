//! Device-wide measurements, independent of execution contexts and allocation pools.
use clumsy_compute::launch::Backend;

/// Identified at discovery, so visibility masks and ordinal remapping cannot
/// silently pair a compute device with a different management device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuSensor {
    pub(crate) backend: Backend,
    pub(crate) pci_bus_id: Box<str>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuActivity {
    pub utilization_percent: Option<u32>,
    pub used_bytes: Option<u64>,
    pub total_bytes: Option<u64>,
}

impl GpuSensor {
    /// Synchronous management queries. A missing sensor or a failed query
    /// leaves the affected reading absent, not zero.
    pub fn sample(&self) -> GpuActivity {
        #[cfg(all(target_os = "linux", feature = "cuda"))]
        if self.backend == Backend::Cuda {
            return nvml::sample(&self.pci_bus_id).unwrap_or_default();
        }
        #[cfg(all(target_os = "linux", feature = "hip"))]
        if self.backend == Backend::Hip {
            let dir = std::path::Path::new("/sys/bus/pci/devices").join(self.pci_bus_id.to_ascii_lowercase());
            let read = |file: &str| std::fs::read_to_string(dir.join(file)).ok()?.trim().parse::<u64>().ok();
            return GpuActivity {
                utilization_percent: read("gpu_busy_percent").filter(|&n| n <= 100).map(|n| n as u32),
                used_bytes: read("mem_info_vram_used"),
                total_bytes: read("mem_info_vram_total"),
            };
        }
        GpuActivity::default()
    }
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
mod nvml {
    use super::GpuActivity;
    use libloading::Library;
    use std::{
        ffi::{
            CString,
            c_char,
            c_void,
        },
        sync::OnceLock,
    };

    // NVML's unversioned memory function uses nvmlMemory_t, NOT nvmlMemory_v2_t.
    // https://docs.nvidia.com/deploy/nvml-api/group__nvmlDeviceQueries.html
    #[repr(C)]
    #[derive(Default)]
    struct Memory {
        total: u64,
        free: u64,
        used: u64,
    }
    #[repr(C)]
    #[derive(Default)]
    struct Utilization {
        gpu: u32,
        memory: u32,
    }
    type Device = *mut c_void;
    struct Api {
        _library: Library,
        by_pci: unsafe extern "C" fn(*const c_char, *mut Device) -> u32,
        utilization: unsafe extern "C" fn(Device, *mut Utilization) -> u32,
        memory: unsafe extern "C" fn(Device, *mut Memory) -> u32,
    }
    impl Api {
        fn load() -> Option<Self> {
            // SAFETY: load the driver's NVML ABI with its exact C signatures.
            // Keep the library and our initialization reference for the process
            // lifetime; NVML permits concurrent calls from sampling workers.
            unsafe {
                let library = Library::new("libnvidia-ml.so.1").ok()?;
                let init = *library.get::<unsafe extern "C" fn() -> u32>(b"nvmlInit_v2\0").ok()?;
                let api = Self {
                    by_pci: *library.get(b"nvmlDeviceGetHandleByPciBusId_v2\0").ok()?,
                    utilization: *library.get(b"nvmlDeviceGetUtilizationRates\0").ok()?,
                    memory: *library.get(b"nvmlDeviceGetMemoryInfo\0").ok()?,
                    _library: library,
                };
                (init() == 0).then_some(api)
            }
        }
    }
    pub(super) fn sample(address: &str) -> Option<GpuActivity> {
        static API: OnceLock<Option<Api>> = OnceLock::new();
        let api = API.get_or_init(Api::load).as_ref()?;
        let address = CString::new(address).ok()?;
        let mut device = std::ptr::null_mut();
        let mut utilization = Utilization::default();
        let mut memory = Memory::default();
        // SAFETY: the address is NUL-terminated, all outputs are live and
        // correctly sized, and only NVML's successful handle is passed back.
        unsafe {
            if (api.by_pci)(address.as_ptr(), &mut device) != 0 {
                return None;
            }
            let busy = (api.utilization)(device, &mut utilization) == 0 && utilization.gpu <= 100;
            let measured = (api.memory)(device, &mut memory) == 0;
            Some(GpuActivity {
                utilization_percent: busy.then_some(utilization.gpu),
                used_bytes: measured.then_some(memory.used),
                total_bytes: measured.then_some(memory.total),
            })
        }
    }
}
