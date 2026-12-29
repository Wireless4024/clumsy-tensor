//! Exact transfers of bounded byte regions. Sources describe bytes, not how
//! to fetch them: the same [`File::region`] works with synchronous files,
//! worker I/O and io_uring. A destination can read straight into its final
//! storage or use a bounded host slot. Neither requires a CPU pointer to
//! device memory.
//!
//! ```
//! use clumsy_runtime::{block_on_bare, transfer};
//!
//! let bytes = b"embedded";
//! let done = block_on_bare(transfer(&bytes[2..], Vec::with_capacity(64)));
//! done.result.unwrap();
//! assert_eq!(done.destination, b"bedded");
//! ```

use crate::{
    BufResult,
    IoBufMut,
    buf::ReadBuffers,
    fs::{
        File,
        FixedIo,
        IoCompletion,
        IoStats,
        Metadata,
        ReadRequest,
        RegisteredBuffers,
        WriteRequest,
        check_extent,
    },
};
use std::io;

/// A finite, addressable sequence, not a stream of one-shot messages.
/// Implementations must keep the extent stable throughout a transfer.
pub trait ByteSource {
    fn byte_len(&self) -> usize;

    /// Fill the entire writable extent at a source-relative offset. Return
    /// the same owner and the actual byte count even on error. Retain the
    /// buffer through completion even if the caller drops the future.
    fn read_host<B: IoBufMut>(&self, offset: usize, buffer: B) -> impl Future<Output = IoCompletion<(), B>>;

    /// The exact retained file view, when available without reading payload.
    fn file_region(&self) -> Option<&FileRegion> {
        None
    }
}

/// A destination owns the choice of final memory or staging. Use
/// [`ByteSource::read_host`] with an owned slot for the portable path.
/// Select a different route only before submitting payload, never by
/// replaying failed I/O. Pending operations must retain all accessed owners
/// through their actual completion, including on cancellation.
pub trait ByteDestination: Sized {
    /// Record actual delivered bytes in `report.completed_bytes` even on
    /// failure. Success requires the entire source, not just one full slot.
    fn receive(
        self,
        source: &impl ByteSource,
        report: &mut TransferReport,
    ) -> impl Future<Output = BufResult<(), Self>>;
}

/// Logical delivery is separate from physical work. In particular, a short
/// read into staging may have read more bytes than reached the destination.
#[derive(Debug, Default)]
pub struct TransferReport {
    pub requested_bytes: usize,
    pub completed_bytes: usize,
    /// Bytes read into intermediate slots, excluding backend-internal copies.
    pub staged_bytes: usize,
    /// Optional specialization rejected before any payload was submitted.
    /// An error after submission is returned in the completion instead.
    pub fallback: Option<io::Error>,
    /// Registration used for a device message. This does not describe
    /// provider-internal copies or establish that submission succeeded.
    #[cfg(not(target_arch = "wasm32"))]
    pub fabric_registration: Option<crate::tagged::DeviceRegistration>,
    /// File operations only. A memory copy has no file submissions.
    pub io: IoStats,
}

impl TransferReport {
    /// Read the next whole staging slot. Physical progress includes a short
    /// read, but only successful slots may be forwarded. The destination
    /// advances `completed_bytes` after its own completion.
    pub async fn stage<B: IoBufMut>(&mut self, source: &impl ByteSource, mut slot: B) -> io::Result<B> {
        let count = slot.bytes_total();
        let read = source.read_host(self.completed_bytes, slot).await;
        self.io.merge(read.io);
        self.staged_bytes += read.completed_bytes;
        read.result?;
        if read.completed_bytes != count || read.buffer.bytes_init() != count {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "incomplete staged read"));
        }
        Ok(read.buffer)
    }
}

/// Both owners are returned on success or failure. Check `result` even when
/// all bytes arrived: a final source-generation check can still fail.
#[must_use]
pub struct TransferCompletion<S, D> {
    pub source: S,
    pub destination: D,
    pub report: TransferReport,
    pub result: io::Result<()>,
}

/// Transfer the entire source into the beginning of the destination. Empty
/// sources do not access either endpoint. A failure does not undo progress.
pub async fn transfer<S: ByteSource, D: ByteDestination>(source: S, destination: D) -> TransferCompletion<S, D> {
    let mut report = TransferReport {
        requested_bytes: source.byte_len(),
        ..TransferReport::default()
    };
    let (mut result, destination) = if report.requested_bytes == 0 {
        (Ok(()), destination)
    } else {
        destination.receive(&source, &mut report).await
    };
    if result.is_ok() && report.completed_bytes != report.requested_bytes {
        result = Err(io::Error::new(io::ErrorKind::InvalidData, "incomplete byte transfer"));
    }
    TransferCompletion {
        source,
        destination,
        report,
        result,
    }
}

impl<T: AsRef<[u8]>> ByteSource for T {
    fn byte_len(&self) -> usize {
        self.as_ref().len()
    }

    async fn read_host<B: IoBufMut>(&self, offset: usize, mut buffer: B) -> IoCompletion<(), B> {
        let len = buffer.bytes_total();
        let bytes = self.as_ref().get(offset..).and_then(|tail| tail.get(..len));
        let result = match bytes {
            Some(bytes) => {
                // SAFETY: the exclusive buffer has room for exactly this many
                // bytes, including any uninitialized capacity in the prefix.
                unsafe {
                    buffer.write_ptr().copy_from_nonoverlapping(bytes.as_ptr(), len);
                    buffer.set_init(len);
                }
                Ok(())
            }
            None => Err(io::ErrorKind::InvalidInput.into()),
        };
        IoCompletion {
            key: (),
            buffer,
            requested_bytes: len,
            completed_bytes: if result.is_ok() { len } else { 0 },
            submitted: false,
            io: IoStats::default(),
            result,
        }
    }
}

impl<B: IoBufMut> ByteDestination for B {
    async fn receive(mut self, source: &impl ByteSource, report: &mut TransferReport) -> BufResult<(), Self> {
        let bytes = source.byte_len();
        if bytes > self.bytes_total() {
            return (
                Err(io::Error::new(io::ErrorKind::InvalidInput, "destination too small")),
                self,
            );
        }
        let read = source.read_host(0, self.slice_mut(..bytes)).await;
        report.completed_bytes = read.completed_bytes;
        report.io = read.io;
        (read.result, read.buffer.into_inner())
    }
}

/// A read-only view of an already opened file. Cloning keeps the same
/// descriptor, admission budget and optional read checks.
#[derive(Clone)]
pub struct FileRegion {
    file: File,
    offset: u64,
    bytes: usize,
    pub(crate) expected: Option<Metadata>,
    pub(crate) fixed: Option<(RegisteredBuffers, FixedIo)>,
}

impl File {
    /// Select an absolute byte range without reopening the file or reading it.
    pub fn region(&self, offset: u64, bytes: usize) -> io::Result<FileRegion> {
        check_extent(offset, bytes, None)?;
        Ok(FileRegion {
            file: self.clone(),
            offset,
            bytes,
            expected: None,
            fixed: None,
        })
    }

    /// Write a source at an absolute offset via one reusable host slot. The
    /// caller must keep source and destination storage disjoint, including
    /// when the same file has been opened under different keys.
    pub fn sink_at<'a>(&self, offset: u64, buffers: &'a ReadBuffers) -> FileSink<'a> {
        FileSink {
            file: self.clone(),
            offset,
            buffers,
        }
    }
}

impl FileRegion {
    pub fn file(&self) -> &File {
        &self.file
    }
    pub fn offset(&self) -> u64 {
        self.offset
    }
    /// Require a regular-file extent and check the retained generation before
    /// and after each exact read, as for [`ReadRequest::checked`].
    pub fn checked(mut self, expected: Metadata) -> io::Result<Self> {
        check_extent(self.offset, self.bytes, Some(expected))?;
        self.expected = Some(expected);
        Ok(self)
    }
    /// Apply the existing fixed host-buffer policy to each read.
    pub fn registered(mut self, buffers: &RegisteredBuffers, policy: FixedIo) -> Self {
        self.fixed = Some((buffers.clone(), policy));
        self
    }
}

impl ByteSource for FileRegion {
    fn byte_len(&self) -> usize {
        self.bytes
    }
    fn file_region(&self) -> Option<&Self> {
        Some(self)
    }
    async fn read_host<B: IoBufMut>(&self, offset: usize, mut buffer: B) -> IoCompletion<(), B> {
        let len = buffer.bytes_total();
        if offset.checked_add(len).is_none_or(|end| end > self.bytes) {
            return IoCompletion {
                key: (),
                buffer,
                requested_bytes: len,
                completed_bytes: 0,
                submitted: false,
                io: IoStats::default(),
                result: Err(io::ErrorKind::InvalidInput.into()),
            };
        }
        let mut request = ReadRequest::new((), self.file.clone(), self.offset + offset as u64, buffer);
        request.expected = self.expected;
        if let Some((buffers, policy)) = &self.fixed {
            request = request.registered(buffers, *policy);
        }
        request.read().await
    }
}

/// A positional file output. Only whole, successful source chunks are
/// forwarded; a failed write can still have partially modified the file.
pub struct FileSink<'a> {
    file: File,
    offset: u64,
    buffers: &'a ReadBuffers,
}
impl ByteDestination for FileSink<'_> {
    async fn receive(self, source: &impl ByteSource, report: &mut TransferReport) -> BufResult<(), Self> {
        let result = async {
            let bytes = source.byte_len();
            check_extent(self.offset, bytes, None)?;
            if let Some(region) = source.file_region()
                && self.file == region.file
                && self.offset.abs_diff(region.offset) < bytes as u64
            {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "overlapping file transfer"));
            }
            let mut slot = self
                .buffers
                .try_acquire_up_to(bytes)?
                .ok_or(io::ErrorKind::WouldBlock)?;
            while report.completed_bytes < bytes {
                let at = report.completed_bytes;
                let count = slot.len().min(bytes - at);
                slot.truncate(count);
                let filled = report.stage(source, slot).await?;
                let write = WriteRequest::new((), self.file.clone(), self.offset + at as u64, filled)
                    .write()
                    .await;
                report.io.merge(write.io);
                report.completed_bytes += write.completed_bytes;
                write.result?;
                slot = write.buffer;
            }
            Ok(())
        }
        .await;
        (result, self)
    }
}
