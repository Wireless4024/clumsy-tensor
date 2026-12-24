//! Owned Linux DMA-BUFs. Exporting memory and mapping it are separate operations.
use crate::{
    BufResult,
    buf::ReadBuffers,
    tagged::{
        MessageDestination,
        TaggedEndpoint,
    },
    transfer::{
        ByteDestination,
        ByteSource,
        TransferReport,
    },
};
use std::{
    io,
    os::fd::{
        AsFd,
        AsRawFd,
        BorrowedFd,
        OwnedFd,
    },
};

/// An exclusive byte range in a DMA-BUF, retaining its exporter and allocation.
/// The descriptor can cover a larger slab. Use only `offset()..offset()+num_bytes()`
/// and retain this owner until all users of the range have finished. A duplicated
/// descriptor does not retain the allocation's access permission.
///
/// This is neither `IoBuf` nor `IoBufMut`: CPU mapping is optional. Pass the
/// export to [`crate::fs::File::register_dma_buf`] for native file reads.
/// Dropping closes the export; use [`Self::close`] to observe the exporter's status.
pub struct DmaBuf {
    fd: Option<OwnedFd>,
    offset: u64,
    len: usize,
    release: Box<dyn Fn(OwnedFd) -> io::Result<()>>,
}

impl AsFd for DmaBuf {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_ref().expect("live DMA-BUF").as_fd()
    }
}

impl DmaBuf {
    /// Take ownership of a device export. Invalid ranges also run `release`.
    ///
    /// # Safety
    /// The exporter must finish prior device work and retain exclusive access
    /// to the range until `release` closes the descriptor. If CPU mapping and
    /// synchronization succeed, the range must be writable ordinary bytes,
    /// disjoint from host buffers. The callback must retain all native owners
    /// it needs, including the allocation lease, and close the FD exactly once.
    pub unsafe fn from_export(
        fd: OwnedFd,
        offset: u64,
        len: usize,
        release: impl Fn(OwnedFd) -> io::Result<()> + 'static,
    ) -> io::Result<Self> {
        if len == 0 || offset.checked_add(len as u64).is_none_or(|end| end > i64::MAX as u64) {
            release(fd)?;
            return Err(io::ErrorKind::InvalidInput.into());
        }
        Ok(Self {
            fd: Some(fd),
            offset,
            len,
            release: Box::new(release),
        })
    }

    /// Byte offset in the exported object, not a host or device address.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    pub fn num_bytes(&self) -> usize {
        self.len
    }

    /// Copy exactly one range through a temporary writable mapping. The export
    /// remains reusable. Cache synchronization is not a GPU fence; an error can
    /// occur after copying, so never publish the destination on failure.
    pub fn write_from_host(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.write_counted(bytes, &mut 0)
    }

    fn write_counted(&mut self, bytes: &[u8], completed: &mut usize) -> io::Result<()> {
        if bytes.len() != self.len {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "DMA-BUF length mismatch"));
        }
        let fd = self.as_fd();
        let mapping = memmap2::MmapOptions::new()
            .offset(self.offset)
            .len(self.len)
            .map_raw(fd.as_raw_fd())?;
        sync(fd, WRITE)?;
        // SAFETY: the export retains this exact writable range. No reference
        // to uninitialized device bytes is formed, even for a suballocation.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapping.as_mut_ptr(), self.len) };
        *completed = bytes.len();
        sync(fd, WRITE | END)
    }

    /// Stage exactly one export's worth of bytes and copy through a CPU
    /// mapping. This explicit route requires a mappable exporter, not a
    /// fabric or ring registration. Close the returned export before GPU use.
    pub fn mapped(self, buffers: &ReadBuffers) -> MappedDestination<'_> {
        MappedDestination { export: self, buffers }
    }

    /// Close once. A native close error does not imply the FD is still valid.
    pub fn close(mut self) -> io::Result<()> {
        (self.release)(self.fd.take().expect("live DMA-BUF"))
    }
}

/// An explicitly CPU-mapped output with one bounded host slot.
pub struct MappedDestination<'a> {
    pub export: DmaBuf,
    buffers: &'a ReadBuffers,
}
impl MappedDestination<'_> {
    fn slot(&self, bytes: usize) -> io::Result<super::ReadBuffer> {
        if bytes != self.export.num_bytes() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "DMA-BUF length mismatch"));
        }
        self.buffers.acquire(bytes)
    }
}
impl ByteDestination for MappedDestination<'_> {
    async fn receive(mut self, source: &impl ByteSource, report: &mut TransferReport) -> BufResult<(), Self> {
        let result = async {
            let slot = self.slot(report.requested_bytes)?;
            let filled = report.stage(source, slot).await?;
            self.export
                .write_counted(filled.as_bytes(), &mut report.completed_bytes)
        }
        .await;
        (result, self)
    }
}
impl MessageDestination for MappedDestination<'_> {
    async fn receive_message(
        mut self,
        endpoint: &TaggedEndpoint,
        tag: u16,
        report: &mut TransferReport,
    ) -> BufResult<(), Self> {
        let result = async {
            let slot = self.slot(report.requested_bytes)?;
            let filled = endpoint.stage_message(tag, slot, report).await?;
            self.export
                .write_counted(filled.as_bytes(), &mut report.completed_bytes)
        }
        .await;
        (result, self)
    }
}

impl Drop for DmaBuf {
    fn drop(&mut self) {
        if let Some(fd) = self.fd.take() {
            let _ = (self.release)(fd);
        }
    }
}

// linux/dma-buf.h: DMA_BUF_IOCTL_SYNC takes a single u64 flags word.
const WRITE: u64 = 2;
const END: u64 = 4;

fn sync(fd: BorrowedFd<'_>, flags: u64) -> io::Result<()> {
    let request = libc::_IOW::<u64>(b'b'.into(), 0);
    loop {
        // SAFETY: the descriptor stays open; the kernel only reads the flags.
        if unsafe { libc::ioctl(fd.as_raw_fd(), request, &flags) } == 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        if !matches!(error.kind(), io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock) {
            return Err(error);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        cell::Cell,
        os::unix::net::UnixStream,
        rc::Rc,
    };

    #[test]
    fn failed_access_and_close_release_the_owner_once() -> io::Result<()> {
        let closes = Rc::new(Cell::new(0));
        let export = |offset| {
            let (socket, _peer) = UnixStream::pair()?;
            let count = closes.clone();
            // SAFETY: this FD cannot map memory. Exercise the rejection and
            // cleanup paths without pretending a file is a working DMA-BUF.
            unsafe {
                DmaBuf::from_export(socket.into(), offset, 8, move |fd| {
                    drop(fd);
                    count.set(count.get() + 1);
                    Err(io::Error::other("failed close"))
                })
            }
        };
        let mut buf = export(64)?;
        assert_eq!(
            buf.write_from_host(&[0; 7]).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert!(buf.write_from_host(&[0; 8]).is_err());
        assert_eq!(closes.get(), 0);
        assert!(buf.close().is_err());
        assert_eq!(closes.get(), 1);
        drop(export(0)?);
        assert_eq!(closes.get(), 2);
        assert!(export(u64::MAX).is_err());
        assert_eq!(closes.get(), 3);
        Ok(())
    }
}
