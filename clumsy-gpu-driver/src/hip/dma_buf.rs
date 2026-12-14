//! Optional ROCr interoperability, independent of the HIP launch ABI.
use super::Buffer;
use clumsy_runtime::buf::DmaBuf;
use std::{
    ffi::c_void,
    io,
    os::fd::{
        FromRawFd,
        IntoRawFd,
        OwnedFd,
    },
};

// hsa/hsa_ext_amd.h: the FD may cover a whole slab, not just this allocation.
type Export = unsafe extern "C" fn(*const c_void, usize, *mut i32, *mut u64) -> u32;
type Close = unsafe extern "C" fn(i32) -> u32;

impl Buffer<u8> {
    /// Export this nonempty view for exclusive writes. Synchronizes its stream
    /// once, then retains a write lease until ROCr closes the export. Overlapping
    /// device accesses are rejected even through other views of this allocation.
    /// Export success does not guarantee a writable CPU mapping.
    pub fn export_dma_buf(&self) -> io::Result<DmaBuf> {
        if self.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty HIP DMA-BUF"));
        }
        let lease = self.lease_write(0..self.len()).map_err(io::Error::other)?;
        let destination = lease.device_ptr(self.stream()).map_err(io::Error::other)?;
        self.stream().synchronize().map_err(io::Error::other)?;
        // SAFETY: HIP has initialized ROCr. Resolve the documented C entry
        // points only on demand and keep their library alive through close.
        let hsa = unsafe { libloading::Library::new("libhsa-runtime64.so.1") }.map_err(io::Error::other)?;
        let export = unsafe { hsa.get::<Export>(b"hsa_amd_portable_export_dmabuf\0") }.map_err(io::Error::other)?;
        let close = *unsafe { hsa.get::<Close>(b"hsa_amd_portable_close_dmabuf\0") }.map_err(io::Error::other)?;
        let mut fd = -1;
        let mut offset = 0;
        // SAFETY: the lease owns this live range; both outputs are writable.
        let status = unsafe { export(destination as *const c_void, self.len(), &mut fd, &mut offset) };
        if status != 0 {
            return Err(io::Error::other(format!("hsa_amd_portable_export_dmabuf: {status:#x}")));
        }
        let release = move |fd: OwnedFd| {
            let _keep_alive = (&hsa, &lease);
            // SAFETY: return the sole descriptor to its exporter, never retry.
            let status = unsafe { close(fd.into_raw_fd()) };
            if status != 0 {
                return Err(io::Error::other(format!("hsa_amd_portable_close_dmabuf: {status:#x}")));
            }
            Ok(())
        };
        // SAFETY: ROCr transferred a fresh FD and the byte offset of this
        // synchronized, exclusively leased view. The callback retains both
        // the allocation and ROCr until the descriptor is closed.
        unsafe { DmaBuf::from_export(OwnedFd::from_raw_fd(fd), offset, self.len(), release) }
    }
}
