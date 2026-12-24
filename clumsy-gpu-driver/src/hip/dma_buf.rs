//! Optional ROCr interoperability, independent of the HIP launch ABI.
use super::Buffer;
use clumsy_runtime::buf::DmaBuf;
use std::{
    ffi::c_void,
    io,
    os::fd::OwnedFd,
};

/// ROCr serves an allocation of up to this many bytes as a fragment of a block that it keeps
/// and reuses once the fragment is freed. A larger one has a block of its own, which goes
/// back to the kernel when it is freed and stays what it was under every mapping of it.
const FRAGMENT_BLOCK: usize = 2 << 20;

impl Buffer<u8> {
    /// Export this nonempty view for exclusive writes. Synchronizes its stream
    /// once, then retains a write lease until ROCr closes the export. Overlapping
    /// device accesses are rejected even through other views of this allocation.
    /// Export success does not guarantee a writable CPU mapping.
    pub fn export_dma_buf(&self) -> io::Result<DmaBuf> {
        if self.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty HIP DMA-BUF"));
        }
        // ROCr has no region of its own behind memory it imported, and exports none.
        if self.allocation().is_mapping() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "memory borrowed from another process has no DMA-BUF export of its own",
            ));
        }
        let lease = self.lease_write(0..self.len()).map_err(io::Error::other)?;
        let destination = lease.device_ptr(self.stream()).map_err(io::Error::other)?;
        self.stream().synchronize().map_err(io::Error::other)?;
        // SAFETY: HIP has initialized ROCr, the lease owns this live range and its stream
        // has just drained.
        let (fd, offset, close) = unsafe { crate::sys::rocr::export_dma_buf(destination as *const c_void, self.len()) }
            .map_err(io::Error::other)?;
        let release = move |fd: OwnedFd| {
            let _keep_alive = &lease;
            close(fd).map_err(io::Error::other)
        };
        // SAFETY: ROCr transferred a fresh FD and the byte offset of this
        // synchronized, exclusively leased view. The callback retains both
        // the allocation and ROCr until the descriptor is closed.
        unsafe { DmaBuf::from_export(fd, offset, self.len(), release) }
    }
}

/// A slab that another process may keep mapped after this one has freed it. It is at least
/// two [fragment blocks](FRAGMENT_BLOCK) long, so nothing this process allocates later is
/// the memory a borrower still writes.
/// # Safety
/// The device is current.
pub(super) unsafe fn lend(d: &super::Native, bytes: usize) -> crate::Result<crate::backend::Loan> {
    let bytes = bytes.max(2 * FRAGMENT_BLOCK);
    let mut pointer = std::ptr::null_mut();
    unsafe {
        super::check(d.api.hipMalloc(&mut pointer, bytes))?;
    }
    // The peer keeps a duplicate, so the export itself goes back to ROCr at once.
    // SAFETY: HIP has initialized ROCr and nothing has been submitted on the new allocation.
    let shared = unsafe { crate::sys::rocr::export_dma_buf(pointer, bytes) }.and_then(|(descriptor, offset, close)| {
        let shared = descriptor.try_clone();
        close(descriptor)?;
        // A block of its own starts where its descriptor does.
        if offset != 0 {
            return Err(crate::Error::Unsupported("ROCr lent a slab out of a block it shares"));
        }
        shared.map_err(|_| crate::Error::Invalid("the exported DMA-BUF descriptor could not be duplicated"))
    });
    match shared {
        Ok(descriptor) => Ok(crate::backend::Loan {
            base: pointer as u64,
            bytes,
            mapping: None,
            descriptor,
        }),
        Err(error) => {
            let _ = unsafe { d.api.hipFree(pointer) };
            Err(error)
        }
    }
}
