//! Owned-buffer stream and positional operations, independent of the execution backend.
//!
//! The interface follows Monoio's AsyncReadRent/AsyncWriteRent ownership model.
//! See THIRD-PARTY-LICENSES for the upstream notices.

use crate::{
    BufResult,
    IoBuf,
    IoBufMut,
};
use std::future::Future;

#[cfg(not(target_arch = "wasm32"))]
pub mod readiness;

/// A source that takes ownership of its destination buffer for each read.
pub trait AsyncRead {
    /// Read into the beginning of the buffer, up to its writable capacity.
    ///
    /// On success, `n` is at most `buf.bytes_total()`, and the first `n` bytes
    /// are initialized. Previously initialized bytes beyond `n` remain valid;
    /// use `n`, not the buffer's length, to identify this operation's output.
    /// Short reads are allowed. Zero means an empty destination or EOF, which
    /// does not promise that a growing source can never produce more bytes.
    ///
    /// The buffer is returned on error too. Dropping a pending operation does
    /// not promise to undo submitted I/O; implementations must keep any buffer
    /// accessed by an outstanding operation alive until that access ends.
    fn read<T: IoBufMut>(&mut self, buf: T) -> impl Future<Output = BufResult<usize, T>>;
}

/// A destination that takes ownership of its source buffer for each write.
pub trait AsyncWrite {
    /// Write from the initialized prefix of the buffer and return its ownership.
    ///
    /// Short writes are allowed; success reports `n <= buf.bytes_init()`.
    /// Empty writes succeed with zero. An error returns the buffer as well,
    /// but does not promise to undo earlier or partially completed I/O.
    fn write<T: IoBuf>(&mut self, buf: T) -> impl Future<Output = BufResult<usize, T>>;

    /// Complete buffered writes and report deferred errors.
    ///
    /// This is not a request for durable storage synchronization (`fsync`).
    fn flush(&mut self) -> impl Future<Output = std::io::Result<()>>;
}

/// An explicit-offset source, independent of any sequential stream cursor.
pub trait AsyncReadAt {
    /// Read into the beginning of the buffer at an absolute byte offset.
    ///
    /// The buffer ownership, initialization, partial-read, EOF, and cancellation
    /// rules are the same as [`AsyncRead::read`]. The returned count, not the
    /// initialized buffer length, identifies this operation's output.
    /// Shared access allows multiple outstanding reads. Whether those reads
    /// execute concurrently depends on the backend.
    fn read_at<T: IoBufMut>(&self, buf: T, offset: u64) -> impl Future<Output = BufResult<usize, T>>;
}

/// An explicit-offset destination, independent of any sequential stream cursor.
pub trait AsyncWriteAt {
    /// Write the initialized prefix at an absolute byte offset.
    ///
    /// The ownership, partial-write, and error rules are the same as
    /// [`AsyncWrite::write`]. Dropping an operation does not roll back I/O.
    fn write_at<T: IoBuf>(&mut self, buf: T, offset: u64) -> impl Future<Output = BufResult<usize, T>>;

    /// Complete buffered writes and report deferred errors, not synchronize storage.
    ///
    /// This does not promise to wait for operations whose futures were dropped.
    fn flush(&mut self) -> impl Future<Output = std::io::Result<()>>;
}

impl<R: AsyncRead + ?Sized> AsyncRead for &mut R {
    fn read<T: IoBufMut>(&mut self, buf: T) -> impl Future<Output = BufResult<usize, T>> {
        (**self).read(buf)
    }
}
impl<W: AsyncWrite + ?Sized> AsyncWrite for &mut W {
    fn write<T: IoBuf>(&mut self, buf: T) -> impl Future<Output = BufResult<usize, T>> {
        (**self).write(buf)
    }
    fn flush(&mut self) -> impl Future<Output = std::io::Result<()>> {
        (**self).flush()
    }
}

impl<R: AsyncReadAt + ?Sized> AsyncReadAt for &mut R {
    fn read_at<T: IoBufMut>(&self, buf: T, offset: u64) -> impl Future<Output = BufResult<usize, T>> {
        (**self).read_at(buf, offset)
    }
}
impl<R: AsyncReadAt + ?Sized> AsyncReadAt for &R {
    fn read_at<T: IoBufMut>(&self, buf: T, offset: u64) -> impl Future<Output = BufResult<usize, T>> {
        (**self).read_at(buf, offset)
    }
}
impl<W: AsyncWriteAt + ?Sized> AsyncWriteAt for &mut W {
    fn write_at<T: IoBuf>(&mut self, buf: T, offset: u64) -> impl Future<Output = BufResult<usize, T>> {
        (**self).write_at(buf, offset)
    }
    fn flush(&mut self) -> impl Future<Output = std::io::Result<()>> {
        (**self).flush()
    }
}
