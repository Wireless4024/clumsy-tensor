//! Read-only topology query on the ROCr runtime already initialized by HIP.
//! The selected HIP ordinal need not be the GPU's ROCr enumeration index.
use crate::{
    Error,
    Result,
};
use core::ffi::c_void;

// hsa/hsa.h, hsa/hsa_ext_amd.h. These attributes all write one uint32_t.
const DEVICE: u32 = 17;
const GPU: u32 = 1;
const COMPUTE_UNIT_COUNT: u32 = 0xa002;
const BDFID: u32 = 0xa006;
const DOMAIN: u32 = 0xa00f;

#[derive(Copy, Clone)]
#[repr(C)]
struct Agent {
    handle: u64,
}
type Info = unsafe extern "C" fn(Agent, u32, *mut c_void) -> u32;
type ExportDmaBuf = unsafe extern "C" fn(*const c_void, usize, *mut i32, *mut u64) -> u32;
type CloseDmaBuf = unsafe extern "C" fn(i32) -> u32;

fn native(status: u32) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    Err(Error::Native {
        api: crate::NativeApi::RocR,
        code: status,
    })
}

/// A range of device memory as a DMA-BUF descriptor, the offset of the range in what the
/// descriptor names (it may cover a larger slab), and the call that returns the descriptor to
/// ROCr. The call keeps the runtime loaded and closes the descriptor exactly once.
pub(crate) type DmaBufExport = (
    std::os::fd::OwnedFd,
    u64,
    alloc::boxed::Box<dyn Fn(std::os::fd::OwnedFd) -> Result<()>>,
);

/// # Safety
/// HIP has initialized ROCr, `pointer` addresses `bytes` of live device memory and no
/// submitted work still uses that range.
pub(crate) unsafe fn export_dma_buf(pointer: *const c_void, bytes: usize) -> Result<DmaBufExport> {
    use std::os::fd::{
        FromRawFd,
        IntoRawFd,
        OwnedFd,
    };
    let load_error = |e: libloading::Error| super::LoadError(alloc::format!("export a ROCr DMA-BUF: {e}"));
    let library = unsafe { libloading::Library::new("libhsa-runtime64.so.1") }.map_err(load_error)?;
    let export = *unsafe { library.get::<ExportDmaBuf>(b"hsa_amd_portable_export_dmabuf\0") }.map_err(load_error)?;
    let close = *unsafe { library.get::<CloseDmaBuf>(b"hsa_amd_portable_close_dmabuf\0") }.map_err(load_error)?;
    let (mut descriptor, mut offset) = (-1, 0);
    // SAFETY: the caller owns the live range; both outputs are writable.
    native(unsafe { export(pointer, bytes, &mut descriptor, &mut offset) })?;
    let release = move |descriptor: OwnedFd| {
        let _loaded = &library;
        // SAFETY: the sole descriptor goes back to its exporter, which closes it.
        native(unsafe { close(descriptor.into_raw_fd()) })
    };
    // SAFETY: ROCr transferred a fresh descriptor.
    Ok((
        unsafe { OwnedFd::from_raw_fd(descriptor) },
        offset,
        alloc::boxed::Box::new(release),
    ))
}
type Iterate = unsafe extern "C" fn(unsafe extern "C" fn(Agent, *mut c_void) -> u32, *mut c_void) -> u32;

struct Query<'a> {
    info: Info,
    address: &'a str,
    units: Option<u32>,
}

impl Query<'_> {
    fn visit(&mut self, agent: Agent) -> core::result::Result<(), u32> {
        let get = |attribute| {
            let mut value = 0u32;
            let status = unsafe { (self.info)(agent, attribute, (&raw mut value).cast()) };
            if status == 0 { Ok(value) } else { Err(status) }
        };
        if get(DEVICE)? == GPU {
            let domain = get(DOMAIN)?;
            let bdf = get(BDFID)?;
            let address = alloc::format!(
                "{domain:04x}:{:02x}:{:02x}.{:x}",
                (bdf >> 8) & 255,
                (bdf >> 3) & 31,
                bdf & 7
            );
            if address.eq_ignore_ascii_case(self.address) {
                let count = get(COMPUTE_UNIT_COUNT)?;
                // Agents at the same PCI address may be partitions. Only use a
                // count if the address uniquely determines it; never sum them.
                self.units = Some(match self.units {
                    Some(other) if other != count => 0,
                    _ => count,
                });
            }
        }
        Ok(())
    }
}

pub(crate) fn compute_units(address: &str) -> Result<u32> {
    unsafe extern "C" fn visit(agent: Agent, data: *mut c_void) -> u32 {
        // hsa_iterate_agents calls synchronously with the supplied Query.
        unsafe { &mut *data.cast::<Query<'_>>() }
            .visit(agent)
            .err()
            .unwrap_or(0)
    }
    let load_error = |e: libloading::Error| super::LoadError(alloc::format!("query ROCr topology: {e}"));
    // libamdhip64 depends on this SONAME. The HIP context owns HSA init/shutdown.
    let library = unsafe { libloading::Library::new("libhsa-runtime64.so.1") }.map_err(load_error)?;
    let iterate = unsafe { library.get::<Iterate>(b"hsa_iterate_agents\0") }.map_err(load_error)?;
    let info = unsafe { library.get::<Info>(b"hsa_agent_get_info\0") }.map_err(load_error)?;
    let mut query = Query {
        address,
        info: *info,
        units: None,
    };
    let status = unsafe { iterate(visit, (&raw mut query).cast()) };
    if status != 0 {
        return Err(Error::Native {
            api: crate::NativeApi::RocR,
            code: status,
        });
    }
    query.units.filter(|&n| n != 0).ok_or(Error::Invalid(
        "no unambiguous ROCr compute-unit count for the HIP device's PCI address",
    ))
}
