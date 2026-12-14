use super::OpenOptions;
use super::registered::{
    Observation,
    Route,
};
use crate::sync::pool::Pool;
use crate::{
    BufResult,
    IoBuf,
    IoBufMut,
};
#[cfg(unix)]
use std::os::fd::{
    AsRawFd,
    RawFd,
};
use std::{
    io::{
        self,
        Write,
    },
    path::Path,
};

/// Std-backed storage for [`super::File`].
///
/// Unix raw descriptors follow [`super::File`]'s borrowing contract.
pub struct File(std::fs::File, Pool<()>);

#[cfg(unix)]
impl AsRawFd for File {
    fn as_raw_fd(&self) -> RawFd {
        self.0.as_raw_fd()
    }
}

impl File {
    /// Open a read-only file without requiring a runtime.
    pub async fn open(path: &Path) -> io::Result<Self> {
        Self::open_with(path, OpenOptions::new().read(true)).await
    }
    /// Create or truncate a write-only file without requiring a runtime.
    pub async fn create(path: &Path) -> io::Result<Self> {
        Self::open_with(path, OpenOptions::new().write(true).create(true).truncate(true)).await
    }
    /// Open with neutral options, selecting std regardless of enabled features.
    pub async fn open_with(path: &Path, options: &OpenOptions) -> io::Result<Self> {
        let work = async {
            options.validate()?;
            options
                .std_options()
                .open(path)
                .map(|file| Self(file, Pool::new((0..options.read_limit(32)).map(|_| ()))))
        };
        #[cfg(feature = "fastrace")]
        let work = super::tracing::result("storage.open", super::tracing::Info::new("std"), work);
        work.await
    }

    pub(super) fn read_concurrency(&self) -> usize {
        self.1.len()
    }

    pub(super) async fn metadata(&self) -> io::Result<super::Metadata> {
        self.0.metadata().map(Into::into)
    }

    pub(super) async fn try_clone_std(&self) -> io::Result<std::fs::File> {
        self.0.try_clone()
    }

    pub(super) async fn read_at<T: IoBufMut>(
        &self,
        buf: T,
        offset: u64,
        observation: Option<Observation<'_>>,
    ) -> BufResult<usize, T> {
        let _lease = self.1.acquire().await;
        if let Some(observation) = &observation {
            observation.submitted(Route::Standard, false);
        }
        let (result, buf) = Self::read_at_sync(&self.0, buf, offset);
        if let Some(observation) = &observation {
            observation.completed(Route::Standard, &result);
        }
        (result, buf)
    }

    pub(super) fn read_at_sync<T: IoBufMut>(file: &std::fs::File, mut buf: T, offset: u64) -> BufResult<usize, T> {
        let initialized = buf.bytes_init();
        let capacity = buf.bytes_total();
        let pointer = buf.write_ptr();
        // std::io::Read requires initialized bytes. Only initialize spare capacity:
        // existing contents and the reported prefix remain intact on an error.
        let destination = unsafe {
            pointer.add(initialized).write_bytes(0, capacity - initialized);
            std::slice::from_raw_parts_mut(pointer, capacity)
        };
        #[cfg(unix)]
        let result = {
            use std::os::unix::fs::FileExt;
            file.read_at(destination, offset)
        };
        #[cfg(windows)]
        let result = {
            use std::os::windows::fs::FileExt;
            file.seek_read(destination, offset)
        };
        #[cfg(not(any(unix, windows)))]
        let result = {
            use std::io::{
                Read,
                Seek,
                SeekFrom,
            };
            let mut file = file;
            file.seek(SeekFrom::Start(offset)).and_then(|_| file.read(destination))
        };
        if let Ok(n) = result {
            unsafe {
                buf.set_init(n);
            }
        }
        (result, buf)
    }

    pub(super) async fn write_at<T: IoBuf>(
        &self,
        buf: T,
        offset: u64,
        observation: Option<Observation<'_>>,
    ) -> BufResult<usize, T> {
        let _lease = self.1.acquire().await;
        if let Some(observation) = &observation {
            observation.submitted(Route::Standard, true);
        }
        let (result, buf) = Self::write_at_sync(&self.0, buf, offset);
        if let Some(observation) = &observation {
            observation.completed(Route::Standard, &result);
        }
        (result, buf)
    }

    pub(super) fn write_at_sync<T: IoBuf>(file: &std::fs::File, buf: T, offset: u64) -> BufResult<usize, T> {
        #[cfg(unix)]
        let result = {
            use std::os::unix::fs::FileExt;
            file.write_at(buf.as_slice(), offset)
        };
        #[cfg(windows)]
        let result = {
            use std::os::windows::fs::FileExt;
            file.seek_write(buf.as_slice(), offset)
        };
        #[cfg(not(any(unix, windows)))]
        let result = {
            use std::io::{
                Seek,
                SeekFrom,
            };
            let mut file = file;
            file.seek(SeekFrom::Start(offset))
                .and_then(|_| file.write(buf.as_slice()))
        };
        (result, buf)
    }
    pub(super) async fn flush(&self) -> io::Result<()> {
        (&self.0).flush()
    }
}
