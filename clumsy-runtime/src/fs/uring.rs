use super::OpenOptions;
use super::registered::{
    FixedRequest,
    Observation,
    Route,
};
use crate::{
    BufResult,
    IoBuf,
    IoBufMut,
    blocking_io::{
        TRANSFER_BYTES,
        execute,
    },
    sync::pool::Pool,
};
#[cfg(unix)]
use std::os::fd::{
    AsRawFd,
    RawFd,
};
use std::{
    io,
    path::Path,
    sync::Arc,
};

/// Positional file on the owned local runtime. Linux reads and writes use its
/// io_uring driver when active. Other file work uses bounded workers with private
/// Send staging; the caller's buffer and admission lease remain on the owner.
pub struct File {
    pub(super) files: Pool<()>,
    pub(super) standard: Arc<std::fs::File>,
}
#[cfg(unix)]
impl AsRawFd for File {
    fn as_raw_fd(&self) -> RawFd {
        self.standard.as_raw_fd()
    }
}
impl File {
    pub async fn open(path: &Path) -> io::Result<Self> {
        Self::open_with(path, OpenOptions::new().read(true)).await
    }
    pub async fn create(path: &Path) -> io::Result<Self> {
        Self::open_with(path, OpenOptions::new().write(true).create(true).truncate(true)).await
    }
    pub async fn open_with(path: &Path, options: &OpenOptions) -> io::Result<Self> {
        let work = async {
            options.validate()?;
            let pool = crate::driver::blocking()?;
            let path = path.to_owned();
            let limit = options.read_limit(32);
            let options = options.std_options();
            let (standard, ()) = execute(pool, (), move |_| Ok(move || options.open(path))).await;
            Ok(Self {
                files: Pool::new((0..limit).map(|_| ())),
                standard: Arc::new(standard?),
            })
        };
        #[cfg(feature = "fastrace")]
        let work = super::tracing::result("storage.open", super::tracing::Info::new("worker"), work);
        work.await
    }
    pub(super) fn read_concurrency(&self) -> usize {
        self.files.len()
    }
    pub(super) async fn metadata(&self) -> io::Result<super::Metadata> {
        let pool = crate::driver::blocking()?;
        let file = self.standard.clone();
        let (result, ()) = execute(pool, (), move |_| Ok(move || file.metadata())).await;
        result.map(Into::into)
    }
    pub(super) async fn try_clone_std(&self) -> io::Result<std::fs::File> {
        let pool = crate::driver::blocking()?;
        let file = self.standard.clone();
        execute(pool, (), move |_| Ok(move || file.try_clone())).await.0
    }
    pub(super) async fn read_at<B: IoBufMut>(
        &self,
        buffer: B,
        offset: u64,
        fixed: Option<&FixedRequest>,
        observation: Option<Observation<'static>>,
    ) -> BufResult<usize, B> {
        #[cfg(target_os = "linux")]
        let mut buffer = buffer;
        #[cfg(target_os = "linux")]
        if let Some(driver) = crate::driver::uring() {
            let fixed = match fixed
                .map(|f| {
                    f.select(
                        &driver,
                        buffer.write_ptr() as usize,
                        buffer.bytes_total(),
                        observation.as_ref(),
                    )
                })
                .transpose()
            {
                Ok(region) => region.flatten(),
                Err(error) => return (Err(error), buffer),
            };
            let permit = self.files.acquire().await;
            return crate::uring::read(
                driver,
                self.standard.clone(),
                buffer,
                offset,
                permit,
                crate::uring::Transfer::host(fixed, observation),
            )
            .await;
        }
        if let Some(fixed) = fixed
            && let Err(error) = fixed.unavailable(observation.as_ref())
        {
            return (Err(error), buffer);
        }
        let pool = match crate::driver::blocking() {
            Ok(pool) => pool,
            Err(error) => return (Err(error), buffer),
        };
        let permit = self.files.acquire().await;
        let file = self.standard.clone();
        let worker_observation = observation.clone();
        let (result, (mut buffer, _permit)) = execute(pool, (buffer, permit), move |(buffer, _)| {
            let count = buffer.bytes_total().min(TRANSFER_BYTES);
            Ok(move || {
                let mut staging = vec![0u8; count];
                if let Some(observation) = &worker_observation {
                    observation.submitted(Route::Worker, false);
                }
                let result = read_at(&file, &mut staging, offset);
                if let Some(observation) = &worker_observation {
                    observation.completed(Route::Worker, &result);
                }
                let count = result?;
                staging.truncate(count);
                Ok(staging)
            })
        })
        .await;
        let result = result.map(|staging| {
            let count = staging.len();
            // SAFETY: the operation still owns this destination exclusively. Only
            // bytes actually read are copied; initialized bytes past count survive.
            unsafe {
                buffer.write_ptr().copy_from_nonoverlapping(staging.as_ptr(), count);
                buffer.set_init(count);
            }
            if let Some(observation) = &observation {
                observation.copied(count);
            }
            count
        });
        (result, buffer)
    }
    pub(super) async fn write_at<B: IoBuf>(
        &self,
        buffer: B,
        offset: u64,
        fixed: Option<&FixedRequest>,
        observation: Option<Observation<'static>>,
    ) -> BufResult<usize, B> {
        #[cfg(target_os = "linux")]
        if let Some(driver) = crate::driver::uring() {
            let fixed = match fixed
                .map(|f| {
                    f.select(
                        &driver,
                        buffer.read_ptr() as usize,
                        buffer.bytes_init(),
                        observation.as_ref(),
                    )
                })
                .transpose()
            {
                Ok(region) => region.flatten(),
                Err(error) => return (Err(error), buffer),
            };
            let permit = self.files.acquire().await;
            return crate::uring::write(
                driver,
                self.standard.clone(),
                buffer,
                offset,
                permit,
                crate::uring::Transfer::host(fixed, observation),
            )
            .await;
        }
        if let Some(fixed) = fixed
            && let Err(error) = fixed.unavailable(observation.as_ref())
        {
            return (Err(error), buffer);
        }
        let pool = match crate::driver::blocking() {
            Ok(pool) => pool,
            Err(error) => return (Err(error), buffer),
        };
        let permit = self.files.acquire().await;
        let file = self.standard.clone();
        let (result, (buffer, _permit)) = execute(pool, (buffer, permit), move |(buffer, _)| {
            let count = buffer.bytes_init().min(TRANSFER_BYTES);
            let staging = buffer.as_slice()[..count].to_vec();
            if let Some(observation) = &observation {
                observation.copied(count);
            }
            Ok(move || {
                if let Some(observation) = &observation {
                    observation.submitted(Route::Worker, true);
                }
                let result = write_at(&file, &staging, offset);
                if let Some(observation) = &observation {
                    observation.completed(Route::Worker, &result);
                }
                result
            })
        })
        .await;
        (result, buffer)
    }
    pub(super) async fn flush(&self) -> io::Result<()> {
        // Writes report native or worker completion before returning. This is not
        // fsync and does not wait for operations whose futures were abandoned.
        Ok(())
    }
}

fn read_at(file: &std::fs::File, buffer: &mut [u8], offset: u64) -> io::Result<usize> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::read_at(file, buffer, offset)
    }
    #[cfg(windows)]
    {
        std::os::windows::fs::FileExt::seek_read(file, buffer, offset)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, buffer, offset);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "positional file workers are unavailable on this platform",
        ))
    }
}
fn write_at(file: &std::fs::File, buffer: &[u8], offset: u64) -> io::Result<usize> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::write_at(file, buffer, offset)
    }
    #[cfg(windows)]
    {
        std::os::windows::fs::FileExt::seek_write(file, buffer, offset)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, buffer, offset);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "positional file workers are unavailable on this platform",
        ))
    }
}
