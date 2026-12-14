//! Owned-buffer positional files on the local runtime, with an explicit synchronous adapter.

use crate::{
    AsyncReadAt,
    AsyncWriteAt,
    BufResult,
    IoBuf,
    IoBufMut,
};
use futures_util::{
    Stream,
    StreamExt,
    stream,
};
#[cfg(unix)]
use std::os::fd::{
    AsRawFd,
    RawFd,
};
use std::{
    io,
    path::Path,
    rc::Rc,
};

mod batch;
#[cfg(target_os = "linux")]
mod dma_buf;
#[cfg(target_os = "linux")]
pub use dma_buf::{
    DmaBufRead,
    RegisteredDmaBuf,
};
pub(crate) mod registered;
pub use registered::{
    FixedFallback,
    FixedIo,
    IoStats,
    RegisteredBuffers,
    RegistrationStats,
    RouteStats,
};
#[path = "fs/std.rs"]
mod std_backend;
#[cfg(feature = "fastrace")]
mod tracing;
pub use batch::{
    IoCompletion,
    ReadRequest,
    WriteRequest,
    read_batch,
    write_batch,
};
#[path = "fs/uring.rs"]
mod uring_backend;

pub use std_backend::File as StdFile;
pub use uring_backend::File as UringFile;

/// Descriptor metadata used to validate a retained file generation.
/// Length and modification time are not a content snapshot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Metadata {
    pub length: u64,
    pub modified: Option<std::time::SystemTime>,
    pub is_file: bool,
}
impl From<std::fs::Metadata> for Metadata {
    fn from(value: std::fs::Metadata) -> Self {
        Self {
            length: value.len(),
            modified: value.modified().ok(),
            is_file: value.is_file(),
        }
    }
}

/// Reusable, backend-neutral options for opening positional files.
///
/// All flags default to false; at least one of `read` or `write` is required.
/// Creation and truncation require write access. Append mode is not supported.
#[derive(Clone, Debug, Default)]
pub struct OpenOptions {
    read: bool,
    write: bool,
    truncate: bool,
    create: bool,
    create_new: bool,
    read_concurrency: Option<usize>,
    #[cfg(target_os = "linux")]
    direct: bool,
}
impl OpenOptions {
    /// Start with all flags disabled.
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable or disable read access.
    pub fn read(&mut self, read: bool) -> &mut Self {
        self.read = read;
        self
    }
    /// Enable or disable write access without truncating existing contents.
    pub fn write(&mut self, write: bool) -> &mut Self {
        self.write = write;
        self
    }
    /// Truncate an existing file to zero bytes when opening it.
    pub fn truncate(&mut self, truncate: bool) -> &mut Self {
        self.truncate = truncate;
        self
    }
    /// Create the file if missing, without truncating an existing file.
    pub fn create(&mut self, create: bool) -> &mut Self {
        self.create = create;
        self
    }
    /// Require a new file, failing if it exists; overrides `create` and `truncate`.
    pub fn create_new(&mut self, create_new: bool) -> &mut Self {
        self.create_new = create_new;
        self
    }

    /// Request Linux `O_DIRECT` at open, as required by [`File::register_dma_buf`].
    /// The target determines alignment requirements for offsets, lengths and
    /// buffers. Ordinary worker staging does not guarantee direct-I/O alignment.
    #[cfg(target_os = "linux")]
    pub fn direct(&mut self, direct: bool) -> &mut Self {
        self.direct = direct;
        self
    }

    fn std_options(&self) -> std::fs::OpenOptions {
        let mut options = std::fs::OpenOptions::new();
        options
            .read(self.read)
            .write(self.write)
            .truncate(self.truncate)
            .create(self.create)
            .create_new(self.create_new);
        #[cfg(target_os = "linux")]
        if self.direct {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(libc::O_DIRECT);
        }
        options
    }

    /// Bound outstanding reads and writes, including both kinds of batches.
    ///
    /// Defaults to 32 shared-handle positional operations. Zero is rejected before
    /// file creation or truncation. The worker fallback also shares the runtime's
    /// global job budget.
    pub fn read_concurrency(&mut self, count: usize) -> &mut Self {
        self.read_concurrency = Some(count);
        self
    }

    fn read_limit(&self, default: usize) -> usize {
        self.read_concurrency.unwrap_or(default)
    }

    fn validate(&self) -> io::Result<()> {
        if self.read_concurrency == Some(0) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "read concurrency must be nonzero",
            ));
        }
        Ok(())
    }

    /// Open for the owned local runtime, independent of enabled adapter features.
    /// Option validation precedes dispatch; filesystem errors come from the open job.
    pub async fn open(&self, path: &Path) -> io::Result<File> {
        UringFile::open_with(path, self).await.map(File::from)
    }
}

/// A file with explicit-offset owned-buffer I/O.
///
/// Opening selects the owned local adapter. Its Linux reads and writes use the
/// current clumsy-runtime io_uring driver. The asynchronous fallback uses bounded
/// workers and private staging; generic buffers and permits stay on their owner.
/// Open, metadata and descriptor duplication also use those workers. These methods
/// require an active clumsy-runtime; explicit StdFile remains runtime independent.
/// Worker transfers are capped at 1 MiB per operation, preserving short-I/O semantics;
/// exact reads continue through the existing batch helpers.
/// Explicit [`StdFile`] construction selects synchronous I/O. Use [`crate::nested`]
/// to drive the owned runtime inside another asynchronous executor.
///
/// Reads share the capacity set by [`OpenOptions::read_concurrency`]. The owned
/// adapter retains the original descriptor. A Linux DMA-BUF transfer can
/// obtain a separate direct reader from that descriptor, not the original path.
/// Fallback is selected before submission. A native operation failure is returned
/// to the caller and is never retried through a different backend.
/// Offsets must fit a signed 64-bit file position. Empty transfers are no-ops,
/// including at otherwise invalid offsets. Reads preserve initialized bytes
/// outside the returned prefix. Successful writes complete before returning;
/// neither writes nor flushing promise durable storage synchronization. Dropped
/// operations may still complete, and are not covered by a subsequent flush.
///
/// On Unix, `AsRawFd` borrows the native descriptor without duplicating it or
/// transferring ownership. Keep the file alive until external users, including
/// registrations, are released. Do not close the descriptor or change its flags.
/// Coordinate external cursor changes and conflicting I/O with this API,
/// including operations that may outlive their dropped futures.
///
/// All variants use a local `Rc`-backed slot pool and are `!Send`/`!Sync`.
/// Concurrent reads share one runtime thread; buffers need not be `Send`.
/// Clones identify the same opened file and share its admission pool. They never
/// reopen a pathname, duplicate a descriptor, or create another permit allowance.
#[derive(Clone)]
pub struct File(Rc<Backend>);
enum Backend {
    Std(StdFile),
    Uring(UringFile),
}

impl From<StdFile> for File {
    fn from(file: StdFile) -> Self {
        Self(Rc::new(Backend::Std(file)))
    }
}
impl From<UringFile> for File {
    fn from(file: UringFile) -> Self {
        Self(Rc::new(Backend::Uring(file)))
    }
}
impl PartialEq for File {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for File {}
impl std::hash::Hash for File {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::ptr::hash(Rc::as_ptr(&self.0), state);
    }
}
impl std::fmt::Debug for File {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("File")
            .field("identity", &Rc::as_ptr(&self.0))
            .field("read_concurrency", &self.read_concurrency())
            .finish()
    }
}
impl File {
    #[cfg(feature = "fastrace")]
    fn trace_backend(&self) -> &'static str {
        match &*self.0 {
            Backend::Std(_) => "std",
            Backend::Uring(_) => "worker",
        }
    }
    #[cfg(feature = "fastrace")]
    fn trace_transfer_backend(&self) -> &'static str {
        #[cfg(target_os = "linux")]
        if matches!(&*self.0, Backend::Uring(_)) && crate::driver::uring().is_some() {
            return "io_uring";
        }
        self.trace_backend()
    }
    fn is_standard(&self) -> bool {
        matches!(&*self.0, Backend::Std(_))
    }
    // Exact requests trace their logical interval once across short operations.
    async fn read_at_untraced<T: IoBufMut>(
        &self,
        mut buf: T,
        offset: u64,
        fixed: Option<&registered::FixedRequest>,
        observation: Option<registered::Observation<'_>>,
    ) -> BufResult<usize, T> {
        if buf.bytes_total() == 0 {
            return (Ok(0), buf);
        }
        if let Err(error) = check_offset(offset) {
            return (Err(error), buf);
        }
        match &*self.0 {
            Backend::Std(file) => {
                if let Some(fixed) = fixed
                    && let Err(error) = fixed.unavailable(observation.as_ref())
                {
                    return (Err(error), buf);
                }
                file.read_at(buf, offset, observation).await
            }
            Backend::Uring(file) => {
                file.read_at(buf, offset, fixed, observation.map(registered::Observation::into_owned))
                    .await
            }
        }
    }
    async fn write_at_untraced<T: IoBuf>(
        &self,
        buf: T,
        offset: u64,
        fixed: Option<&registered::FixedRequest>,
        observation: Option<registered::Observation<'_>>,
    ) -> BufResult<usize, T> {
        if buf.bytes_init() == 0 {
            return (Ok(0), buf);
        }
        if let Err(error) = check_offset(offset) {
            return (Err(error), buf);
        }
        match &*self.0 {
            Backend::Std(file) => {
                if let Some(fixed) = fixed
                    && let Err(error) = fixed.unavailable(observation.as_ref())
                {
                    return (Err(error), buf);
                }
                file.write_at(buf, offset, observation).await
            }
            Backend::Uring(file) => {
                file.write_at(buf, offset, fixed, observation.map(registered::Observation::into_owned))
                    .await
            }
        }
    }
    /// Open an existing file for reading on the owned local runtime.
    pub async fn open(path: &Path) -> io::Result<Self> {
        OpenOptions::new().read(true).open(path).await
    }

    /// Open for writing on the owned local runtime, creating or truncating the file.
    pub async fn create(path: &Path) -> io::Result<Self> {
        OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .await
    }

    /// Query the opened descriptor, never its pathname, using its selected backend.
    pub async fn metadata(&self) -> io::Result<Metadata> {
        let work = async {
            match &*self.0 {
                Backend::Std(file) => file.metadata().await,
                Backend::Uring(file) => file.metadata().await,
            }
        };
        #[cfg(feature = "fastrace")]
        let work = tracing::result("storage.metadata", tracing::Info::new(self.trace_backend()), work);
        work.await
    }

    /// Duplicate the retained descriptor for external registration or inspection.
    /// This does not reopen the path. The duplicate may share its seek cursor;
    /// external users must coordinate cursor changes and conflicting I/O.
    pub async fn try_clone_std(&self) -> io::Result<std::fs::File> {
        let work = async {
            match &*self.0 {
                Backend::Std(file) => file.try_clone_std().await,
                Backend::Uring(file) => file.try_clone_std().await,
            }
        };
        #[cfg(feature = "fastrace")]
        let work = tracing::result("storage.duplicate", tracing::Info::new(self.trace_backend()), work);
        work.await
    }

    /// The per-file capacity, shared by direct reads/writes and all batches.
    pub fn read_concurrency(&self) -> usize {
        match &*self.0 {
            Backend::Std(file) => file.read_concurrency(),
            Backend::Uring(file) => file.read_concurrency(),
        }
    }

    /// Read independent absolute offsets, yielding `(input_index, buffer, result)`.
    ///
    /// Takes ownership of a finite batch, accepting arrays or dynamic iterators.
    /// Nothing is submitted until the stream is polled. Results are yielded as
    /// available, not in input order; one error does not cancel other requests.
    /// Each buffer is returned exactly once if the stream is exhausted. Counts
    /// retain [`AsyncReadAt::read_at`]'s short-read and initialization semantics.
    ///
    /// Dropping the stream discards unsubmitted requests and abandons outstanding
    /// results. Submitted I/O may still complete; its backend retains any memory
    /// it still accesses. Unyielded buffers are released, not returned to the caller.
    /// Dropping a `next()` future alone does not cancel the stream's requests.
    pub fn read_batch_at<T: IoBufMut>(
        &self,
        requests: impl IntoIterator<Item = (T, u64)>,
    ) -> impl Stream<Item = (usize, T, io::Result<usize>)> + '_ {
        let requests = requests.into_iter().collect::<Vec<_>>();
        stream::iter(requests.into_iter().enumerate())
            .map(move |(index, (buf, offset))| async move {
                let (result, buf) = self.read_at(buf, offset).await;
                (index, buf, result)
            })
            .buffer_unordered(self.read_concurrency())
    }
}

#[cfg(unix)]
impl AsRawFd for File {
    fn as_raw_fd(&self) -> RawFd {
        match &*self.0 {
            Backend::Std(file) => file.as_raw_fd(),
            Backend::Uring(file) => file.as_raw_fd(),
        }
    }
}

/// Check the entire logical extent before its first chunk can affect storage.
pub(crate) fn check_extent(offset: u64, bytes: usize, expected: Option<Metadata>) -> io::Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let Some(end) = offset.checked_add(bytes as u64).filter(|&end| end <= i64::MAX as u64) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "range exceeds signed file offsets",
        ));
    };
    if expected.is_some_and(|meta| !meta.is_file || end > meta.length) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "read range exceeds source extent",
        ));
    }
    Ok(())
}

fn check_offset(offset: u64) -> io::Result<()> {
    // In particular, u64::MAX must never become io_uring's current-position sentinel.
    i64::try_from(offset).map(|_| ()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "offset exceeds a signed 64-bit file position",
        )
    })
}

impl AsyncReadAt for File {
    async fn read_at<T: IoBufMut>(&self, buf: T, offset: u64) -> BufResult<usize, T> {
        #[cfg(feature = "fastrace")]
        let mut buf = buf;
        #[cfg(feature = "fastrace")]
        let info = tracing::Info::new(self.trace_transfer_backend()).transfer("read", buf.bytes_total(), offset);
        let work = self.read_at_untraced(buf, offset, None, None);
        #[cfg(feature = "fastrace")]
        let work = tracing::buffer("storage.read", info, work);
        work.await
    }
}
impl AsyncWriteAt for File {
    async fn write_at<T: IoBuf>(&mut self, buf: T, offset: u64) -> BufResult<usize, T> {
        #[cfg(feature = "fastrace")]
        let info = tracing::Info::new(self.trace_transfer_backend()).transfer("write", buf.bytes_init(), offset);
        let work = self.write_at_untraced(buf, offset, None, None);
        #[cfg(feature = "fastrace")]
        let work = tracing::buffer("storage.write", info, work);
        work.await
    }
    async fn flush(&mut self) -> io::Result<()> {
        #[cfg(feature = "fastrace")]
        let info = tracing::Info::new(self.trace_backend());
        let work = async {
            match &*self.0 {
                Backend::Std(file) => file.flush().await,
                Backend::Uring(file) => file.flush().await,
            }
        };
        #[cfg(feature = "fastrace")]
        let work = tracing::result("storage.flush", info, work);
        work.await
    }
}

#[cfg(test)]
#[path = "fs/tests.rs"]
mod tests;
