//! Keyed exact reads and writes sharing opened files and direct-I/O admission.
use super::{
    File,
    FixedIo,
    IoStats,
    Metadata,
    RegisteredBuffers,
    registered::{
        FixedRequest,
        Observation,
    },
};
use crate::{
    IoBuf,
    IoBufMut,
};
use futures_util::{
    Stream,
    stream::FuturesUnordered,
};
use std::io;

/// One owned destination and absolute source offset. The destination's writable
/// extent is the request length; use an owned region to select part of a backing.
pub struct ReadRequest<K, B> {
    pub key: K,
    pub file: File,
    pub offset: u64,
    pub buffer: B,
    /// Optional immutable-source check using metadata from the opened descriptor.
    /// Length/mtime catch common changes; they do not certify a content snapshot.
    pub expected: Option<Metadata>,
    fixed: Option<FixedRequest>,
}
impl<K, B> ReadRequest<K, B> {
    pub fn new(key: K, file: File, offset: u64, buffer: B) -> Self {
        Self {
            key,
            file,
            offset,
            buffer,
            expected: None,
            fixed: None,
        }
    }
    pub fn checked(mut self, expected: Metadata) -> Self {
        self.expected = Some(expected);
        self
    }
    pub fn registered(mut self, buffers: &RegisteredBuffers, policy: FixedIo) -> Self {
        self.fixed = Some(FixedRequest {
            buffers: buffers.clone(),
            policy,
        });
        self
    }
}

/// Completion owns the original buffer on success and error. Partial progress is
/// separate from exact success. Writes may have effects before an error; success
/// means I/O completion, not fsync durability. Abandonment does not roll back I/O.
pub struct IoCompletion<K, B> {
    pub key: K,
    pub buffer: B,
    pub requested_bytes: usize,
    pub completed_bytes: usize,
    pub submitted: bool,
    pub io: IoStats,
    pub result: io::Result<()>,
}

impl<K, B: IoBufMut> ReadRequest<K, B> {
    pub async fn read(self) -> IoCompletion<K, B> {
        let Self {
            key,
            file,
            offset,
            mut buffer,
            expected,
            fixed,
        } = self;
        let length = buffer.bytes_total();
        #[cfg(feature = "fastrace")]
        let info = super::tracing::Info::new(file.trace_transfer_backend()).transfer("read", length, offset);
        let work = async move {
            let mut completed = 0;
            let synchronous = std::sync::Mutex::new(IoStats::default());
            let observation = Observation::new(
                fixed.as_ref().map(|f| &f.buffers),
                file.is_standard().then_some(&synchronous),
            );
            let result = 'read: {
                if length == 0 {
                    break 'read Ok(());
                }
                if let Err(error) = super::check_extent(offset, length, expected) {
                    break 'read Err(error);
                }
                if let Some(expected) = expected
                    && let Err(error) = check_generation(&file, expected).await
                {
                    break 'read Err(error);
                }
                let result = loop {
                    if completed == length {
                        break Ok(());
                    }
                    let view = buffer.slice_mut(completed..length);
                    let (result, view) = file
                        .read_at_untraced(
                            view,
                            offset + completed as u64,
                            fixed.as_ref(),
                            Some(observation.clone()),
                        )
                        .await;
                    buffer = view.into_inner();
                    match result {
                        Ok(0) => {
                            break Err(io::Error::new(io::ErrorKind::UnexpectedEof, "incomplete file range"));
                        }
                        Ok(count) if count <= length - completed => completed += count,
                        Ok(_) => {
                            break Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "file read exceeded destination",
                            ));
                        }
                        Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                        Err(error) => break Err(error),
                    }
                };
                if result.is_err() {
                    break 'read result;
                }
                match expected {
                    Some(expected) => check_generation(&file, expected).await,
                    None => Ok(()),
                }
            };
            let io = observation.stats();
            IoCompletion {
                key,
                buffer,
                requested_bytes: length,
                completed_bytes: completed,
                submitted: io.submitted(),
                io,
                result,
            }
        };
        #[cfg(feature = "fastrace")]
        let work = super::tracing::exact("storage.read_exact", info, work);
        work.await
    }
}
pub(super) async fn check_generation(file: &File, expected: Metadata) -> io::Result<()> {
    if file.metadata().await? != expected {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "source generation changed"));
    }
    Ok(())
}

/// Submit a finite set of owned destinations, yielding completions as available.
/// Nothing executes until polled. Every file key shares its backend's admission
/// across batches and direct reads; this function creates no worker or file pool.
/// The caller supplies the byte budget through its destination leases. Dropping
/// the stream abandons results; submitted operations retain any bytes they access.
pub fn read_batch<K, B: IoBufMut>(
    requests: impl IntoIterator<Item = ReadRequest<K, B>>,
) -> impl Stream<Item = IoCompletion<K, B>> {
    requests
        .into_iter()
        .map(ReadRequest::read)
        .collect::<FuturesUnordered<_>>()
}

/// One owned initialized source and absolute destination offset. Uses the same
/// per-file capacity as reads; callers bound bytes with their source leases.
pub struct WriteRequest<K, B> {
    pub key: K,
    pub file: File,
    pub offset: u64,
    pub buffer: B,
    fixed: Option<FixedRequest>,
}
impl<K, B> WriteRequest<K, B> {
    pub fn new(key: K, file: File, offset: u64, buffer: B) -> Self {
        Self {
            key,
            file,
            offset,
            buffer,
            fixed: None,
        }
    }
    pub fn registered(mut self, buffers: &RegisteredBuffers, policy: FixedIo) -> Self {
        self.fixed = Some(FixedRequest {
            buffers: buffers.clone(),
            policy,
        });
        self
    }
}
impl<K, B: IoBuf> WriteRequest<K, B> {
    pub async fn write(self) -> IoCompletion<K, B> {
        let Self {
            key,
            file,
            offset,
            mut buffer,
            fixed,
        } = self;
        let length = buffer.bytes_init();
        #[cfg(feature = "fastrace")]
        let info = super::tracing::Info::new(file.trace_transfer_backend()).transfer("write", length, offset);
        let work = async move {
            let synchronous = std::sync::Mutex::new(IoStats::default());
            let observation = Observation::new(
                fixed.as_ref().map(|f| &f.buffers),
                file.is_standard().then_some(&synchronous),
            );
            let mut completed = 0;
            let result = 'write: {
                if length == 0 {
                    break 'write Ok(());
                }
                if let Err(error) = super::check_extent(offset, length, None) {
                    break 'write Err(error);
                }
                loop {
                    if completed == length {
                        break Ok(());
                    }
                    let view = buffer.slice(completed..length);
                    let (result, view) = file
                        .write_at_untraced(
                            view,
                            offset + completed as u64,
                            fixed.as_ref(),
                            Some(observation.clone()),
                        )
                        .await;
                    buffer = view.into_inner();
                    match result {
                        Ok(0) => break Err(io::Error::new(io::ErrorKind::WriteZero, "incomplete file range")),
                        Ok(count) if count <= length - completed => completed += count,
                        Ok(_) => break Err(io::Error::new(io::ErrorKind::InvalidData, "file write exceeded source")),
                        Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                        Err(error) => break Err(error),
                    }
                }
            };
            let io = observation.stats();
            IoCompletion {
                key,
                buffer,
                requested_bytes: length,
                completed_bytes: completed,
                submitted: io.submitted(),
                io,
                result,
            }
        };
        #[cfg(feature = "fastrace")]
        let work = super::tracing::exact("storage.write_exact", info, work);
        work.await
    }
}

/// Exact owned writes with independent completions. No I/O begins before polling;
/// dropping the stream abandons results while each submitted operation retains
/// its source, file, registration and admission through physical completion.
pub fn write_batch<K, B: IoBuf>(
    requests: impl IntoIterator<Item = WriteRequest<K, B>>,
) -> impl Stream<Item = IoCompletion<K, B>> {
    requests
        .into_iter()
        .map(WriteRequest::write)
        .collect::<FuturesUnordered<_>>()
}
