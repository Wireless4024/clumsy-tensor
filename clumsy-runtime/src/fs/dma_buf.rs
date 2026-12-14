use super::{
    Backend,
    File,
    FixedIo,
    batch::check_generation,
    registered::Observation,
};
use crate::{
    blocking_io::execute,
    buf::DmaBuf,
    transfer::{
        ByteSource,
        FileRegion,
        TransferReport,
    },
    uring::registered::DmaRegistration,
};
use std::{
    io,
    ops::Range,
    os::fd::AsRawFd,
    os::unix::fs::{
        FileTypeExt,
        MetadataExt,
        OpenOptionsExt,
    },
    rc::Rc,
    sync::Arc,
};

/// A DMA-BUF destination bound to a single open file and Linux runtime.
/// Reuse it for disjoint reads. Dropping the owner releases the export only
/// after outstanding operations retire and the slot is removed. This is not
/// a CPU mapping, a device fence, or a guarantee of hardware peer-to-peer DMA.
pub struct RegisteredDmaBuf {
    native: Rc<DmaRegistration>,
    file: File,
    target: Arc<std::fs::File>,
}

impl File {
    /// Bind an exclusive export to this file and the active io_uring driver.
    /// Requires [`super::OpenOptions::direct`], a readable file and kernel,
    /// target and exporter support for native DMA-BUF I/O. Failure drops the
    /// export. No worker, host mapping or buffered fallback is attempted.
    pub fn register_dma_buf(&self, buffer: DmaBuf) -> io::Result<RegisteredDmaBuf> {
        let Backend::Uring(file) = &*self.0 else {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "DMA-BUF reads require the owned file adapter",
            ));
        };
        if !is_direct(&file.standard)? {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "DMA-BUF reads require a readable O_DIRECT file",
            ));
        }
        self.bind_dma_buf(file.standard.clone(), buffer)
    }
    fn bind_dma_buf(&self, target: Arc<std::fs::File>, buffer: DmaBuf) -> io::Result<RegisteredDmaBuf> {
        Ok(RegisteredDmaBuf {
            native: DmaRegistration::new(&target, buffer)?,
            file: self.clone(),
            target,
        })
    }
}

fn is_direct(file: &std::fs::File) -> io::Result<bool> {
    // SAFETY: F_GETFL takes no third argument and borrows this live file.
    let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
    if flags < 0 {
        return Err(io::Error::last_os_error());
    }
    if flags & libc::O_ACCMODE == libc::O_WRONLY || flags & libc::O_PATH != 0 {
        return Err(io::ErrorKind::PermissionDenied.into());
    }
    Ok(flags & libc::O_DIRECT != 0)
}

impl RegisteredDmaBuf {
    /// Submit one `READ_FIXED` into a byte range **relative to the exported
    /// view**. Returns the actual count, possibly short. The length must fit
    /// `u32`; the target enforces direct I/O alignment. An empty in-bounds
    /// range is a no-op.
    ///
    /// An overlapping outstanding range returns `WouldBlock`. Abandoning a
    /// read is not a barrier: its destination remains leased until retirement.
    /// Wait for all reads and drop the registration before device access.
    pub async fn read_at(&self, destination: Range<usize>, offset: u64) -> io::Result<usize> {
        self.read_observed(destination, offset, None).await
    }
    async fn read_observed(
        &self,
        destination: Range<usize>,
        offset: u64,
        observation: Option<Observation<'static>>,
    ) -> io::Result<usize> {
        let Backend::Uring(file) = &*self.file.0 else {
            unreachable!()
        };
        let length = destination.len();
        let Some(read) = self.native.reserve(destination)? else {
            return Ok(0);
        };
        if offset
            .checked_add(length as u64)
            .is_none_or(|end| end > i64::MAX as u64)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "read range exceeds signed file offsets",
            ));
        }
        let work = async {
            let permit = file.files.acquire().await;
            (read.submit(self.target.clone(), offset, permit, observation).await, ())
        };
        #[cfg(feature = "fastrace")]
        let work = super::tracing::buffer(
            "storage.read",
            super::tracing::Info::new("io_uring").transfer("read", length, offset),
            work,
        );
        work.await.0
    }
}

// A dup would share O_DIRECT with the portable reader. Open a new description
// from the retained descriptor on a worker, never by resolving the input path.
fn direct_reader(file: Arc<std::fs::File>) -> io::Result<Arc<std::fs::File>> {
    if is_direct(&file)? {
        return Ok(file);
    }
    let original = file.metadata()?;
    if !original.is_file() && !original.file_type().is_block_device() {
        return Err(io::ErrorKind::Unsupported.into());
    }
    let reader = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(format!("/proc/self/fd/{}", file.as_raw_fd()))?;
    let other = reader.metadata()?;
    if (original.dev(), original.ino()) != (other.dev(), other.ino()) {
        return Err(io::Error::other("direct reader does not identify the retained file"));
    }
    Ok(Arc::new(reader))
}

#[cfg(any(target_env = "gnu", target_env = "musl"))]
fn alignment(file: &std::fs::File) -> io::Result<(u64, usize)> {
    let mut stat = std::mem::MaybeUninit::uninit();
    // SAFETY: AT_EMPTY_PATH queries the retained FD. Successful statx initializes the output.
    let rc = unsafe {
        libc::statx(
            file.as_raw_fd(),
            c"".as_ptr(),
            libc::AT_EMPTY_PATH,
            libc::STATX_DIOALIGN,
            stat.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    let stat = unsafe { stat.assume_init() };
    if stat.stx_mask & libc::STATX_DIOALIGN == 0 || stat.stx_dio_mem_align == 0 || stat.stx_dio_offset_align == 0 {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "unknown direct I/O alignment",
        ));
    }
    Ok((stat.stx_dio_mem_align.into(), stat.stx_dio_offset_align as usize))
}
#[cfg(not(any(target_env = "gnu", target_env = "musl")))]
fn alignment(_: &std::fs::File) -> io::Result<(u64, usize)> {
    Err(io::ErrorKind::Unsupported.into())
}

/// An exact file-to-export transfer admitted before payload submission.
/// Dropping it unused releases the registration without reading the source.
pub struct DmaBufRead<'a> {
    source: &'a FileRegion,
    destination: RegisteredDmaBuf,
}

impl FileRegion {
    /// Prepare a native read without changing file flags or the admission
    /// budget. Only a preparation error permits selecting a host route.
    /// The callback must return the exclusive export for this exact extent.
    pub async fn prepare_dma_buf(&self, export: impl FnOnce() -> io::Result<DmaBuf>) -> io::Result<DmaBufRead<'_>> {
        let Backend::Uring(file) = &*self.file().0 else {
            return Err(io::ErrorKind::Unsupported.into());
        };
        if crate::driver::uring().is_none() || matches!(self.fixed, Some((_, FixedIo::Require))) {
            return Err(io::ErrorKind::Unsupported.into());
        }
        let retained = file.standard.clone();
        let (result, ()) = execute(crate::driver::blocking()?, (), move |_| {
            Ok(move || {
                let target = direct_reader(retained)?;
                let align = alignment(&target)?;
                Ok((target, align))
            })
        })
        .await;
        let (target, (memory, offset)) = result?;
        if !self.offset().is_multiple_of(offset as u64) || !self.byte_len().is_multiple_of(offset) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "unaligned direct file range",
            ));
        }
        let buffer = export()?;
        if buffer.num_bytes() != self.byte_len() || !buffer.offset().is_multiple_of(memory) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "incompatible DMA-BUF extent or alignment",
            ));
        }
        Ok(DmaBufRead {
            source: self,
            destination: self.file().bind_dma_buf(target, buffer)?,
        })
    }
}
impl DmaBufRead<'_> {
    /// Consume the export, reporting bytes actually written even on error.
    /// Do not retry through another route, including after short progress.
    pub async fn read(self, report: &mut TransferReport) -> io::Result<()> {
        let source = self.source;
        if let Some(expected) = source.expected {
            check_generation(source.file(), expected).await?;
        }
        let observation = Observation::default();
        let mut at = 0;
        let result = loop {
            if at == source.byte_len() {
                break Ok(());
            }
            // Keep each SQE length representable and aligned across large regions.
            let end = source.byte_len().min(at.saturating_add(1 << 30));
            match self
                .destination
                .read_observed(at..end, source.offset() + at as u64, Some(observation.clone()))
                .await
            {
                Ok(0) => break Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => at += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => break Err(e),
            }
        };
        report.completed_bytes = at;
        report.io.merge(observation.stats());
        result?;
        self.destination.native.release()?;
        if let Some(expected) = source.expected {
            check_generation(source.file(), expected).await?;
        }
        Ok(())
    }
}
