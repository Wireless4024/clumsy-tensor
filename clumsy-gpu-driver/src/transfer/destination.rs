//! Route selection ends when payload transfer starts. A failed read or GPU
//! completion is not an invitation to overwrite the same bytes another way.
use super::{
    HostSlot,
    TransferPool,
};
use crate::{
    Buffer,
    GpuBackend,
    file_io::{
        IoOptions,
        IoPolicy,
        IoProvider,
    },
};
use clumsy_runtime::{
    BufResult,
    tagged::{
        Direction,
        MessageDestination,
        TaggedEndpoint,
    },
    transfer::{
        ByteDestination,
        ByteSource,
        TransferCompletion,
        TransferReport,
    },
};
use std::{
    io,
    rc::Rc,
};

/// An owned byte view with a reusable, bounded host fallback. Only the
/// requested prefix is written. Use the returned buffer only after checking
/// the transfer result; an error is not a rollback.
pub struct DeviceDestination<'a, B: GpuBackend> {
    pub buffer: Buffer<B, u8>,
    pool: &'a TransferPool<B>,
    options: IoOptions,
}

impl<B: GpuBackend> TransferPool<B> {
    /// Adapt a buffer on this pool's stream to [`clumsy_runtime::transfer()`]
    /// or [`TaggedEndpoint::recv_into`]. Auto tries eligible Linux DMA-BUF
    /// file reads or opted-in fabric registration before using a host slot.
    /// A registered receive can change a prefix even on a length mismatch.
    pub fn destination(&self, buffer: Buffer<B, u8>) -> DeviceDestination<'_, B> {
        DeviceDestination {
            buffer,
            pool: self,
            options: IoOptions::default(),
        }
    }

    fn slot(&self, bytes: usize) -> io::Result<HostSlot<B>> {
        self.try_acquire(bytes)
            .map_err(io::Error::other)?
            .ok_or(io::ErrorKind::WouldBlock.into())
    }

    /// Send this initialized byte view as one tagged message. Prefer the
    /// endpoint's device registration in Auto mode, otherwise download to
    /// one reusable slot. Completion is local, not a remote acknowledgement.
    pub async fn send_device(
        &self,
        endpoint: &TaggedEndpoint,
        tag: u16,
        source: Buffer<B, u8>,
        options: IoOptions,
    ) -> TransferCompletion<Buffer<B, u8>, ()> {
        let bytes = source.len();
        let mut report = TransferReport {
            requested_bytes: bytes,
            ..Default::default()
        };
        let result = async {
            endpoint.check_message(bytes)?;
            if !Rc::ptr_eq(self.stream(), source.stream()) {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "source stream mismatch"));
            }
            if registered_message(endpoint, tag, &source, Direction::Send, options, &mut report).await? {
                return Ok(());
            }
            let mut slot = self.slot(bytes)?;
            if bytes != 0 {
                let (view, permission) = source
                    .lease_read(std::slice::from_ref(&(0..bytes)))
                    .map_err(io::Error::other)?
                    .into_parts();
                let download = self
                    .submit(slot, view, permission, false, Some(&mut report.staged_bytes))
                    .map_err(io::Error::other)?;
                (slot, _) = download
                    .delivery(&mut report.staged_bytes, bytes)
                    .await
                    .map_err(io::Error::other)?;
            }
            endpoint.send_tagged(tag, slot).await.0?;
            report.completed_bytes = bytes;
            Ok(())
        }
        .await;
        TransferCompletion {
            source,
            destination: (),
            report,
            result,
        }
    }
}

// Only an unsubmitted operation can return false. Execution errors, including
// MR release failure after a successful CQ event, are always terminal.
async fn registered_message<B: GpuBackend>(
    endpoint: &TaggedEndpoint,
    tag: u16,
    buffer: &Buffer<B, u8>,
    direction: Direction,
    options: IoOptions,
    report: &mut TransferReport,
) -> io::Result<bool> {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    if options.provider == IoProvider::Auto && options.policy != IoPolicy::Staged && !buffer.is_empty() {
        match buffer.register_message(endpoint, tag, direction) {
            Ok(message) => return message.execute(report).await.map(|()| true),
            Err(error) => {
                // An unavailable MR or exclusive export can stage. A failed
                // producer sync or deferred driver error cannot be retried
                // as a download of potentially unfinished device data.
                let gpu_error = error.get_ref().and_then(|e| e.downcast_ref::<crate::Error>());
                if options.policy == IoPolicy::DirectRequired
                    || !matches!(gpu_error, None | Some(crate::Error::Access(_)))
                {
                    return Err(error);
                }
                report.fallback = Some(error);
            }
        }
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    let _ = (endpoint, tag, buffer, direction, report);
    if options.policy == IoPolicy::DirectRequired {
        return Err(io::ErrorKind::Unsupported.into());
    }
    Ok(false)
}

impl<B: GpuBackend> DeviceDestination<'_, B> {
    /// `Staged` or `Portable` skips native registration. `DirectRequired` cannot
    /// be combined with `Portable` and never submits host payload I/O.
    pub fn with_io_options(mut self, options: IoOptions) -> Self {
        self.options = options;
        self
    }

    fn prefix(&self, bytes: usize) -> io::Result<Buffer<B, u8>> {
        if !Rc::ptr_eq(self.buffer.stream(), self.pool.stream()) || bytes > self.buffer.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "destination stream or extent mismatch",
            ));
        }
        self.buffer.slice(0..bytes).map_err(io::Error::other)
    }

    async fn deliver(&self, source: &impl ByteSource, report: &mut TransferReport) -> io::Result<()> {
        let bytes = report.requested_bytes;
        let destination = self.prefix(bytes)?;
        if self.options.provider == IoProvider::Auto && self.options.policy != IoPolicy::Staged {
            #[cfg(target_os = "linux")]
            if let Some(file) = source.file_region() {
                match file.prepare_dma_buf(|| B::export_destination(&destination)).await {
                    Ok(read) => return read.read(report).await,
                    Err(error) if self.options.policy == IoPolicy::DirectRequired => return Err(error),
                    Err(error) => report.fallback = Some(error),
                }
            }
        }
        if self.options.policy == IoPolicy::DirectRequired {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "a native file read is required",
            ));
        }

        // Claim the whole prefix before the first await on a source. The
        // completion retains the same permission even on a failed drain.
        let (view, permission) = destination
            .lease_write(0..bytes)
            .map_err(io::Error::other)?
            .into_parts();
        let permission = Rc::new(permission);
        let mut slot = self
            .pool
            .try_acquire_up_to(bytes)
            .map_err(io::Error::other)?
            .ok_or(io::ErrorKind::WouldBlock)?;
        while report.completed_bytes < bytes {
            let at = report.completed_bytes;
            let count = slot.len().min(bytes - at);
            slot.truncate(count);
            let filled = report.stage(source, slot).await?;
            let chunk = view.slice(at..at + count).map_err(io::Error::other)?;
            slot = self.upload(filled, chunk, permission.clone(), report).await?;
        }
        Ok(())
    }

    async fn upload(
        &self,
        filled: HostSlot<B>,
        chunk: Buffer<B, u8>,
        permission: Rc<crate::resource::TransferPermission<B>>,
        report: &mut TransferReport,
    ) -> io::Result<HostSlot<B>> {
        let count = filled.len();
        let upload = self
            .pool
            .submit(filled, chunk, permission, true, Some(&mut report.completed_bytes))
            .map_err(io::Error::other)?;
        let (slot, _) = upload
            .delivery(&mut report.completed_bytes, count)
            .await
            .map_err(io::Error::other)?;
        Ok(slot)
    }
}

impl<B: GpuBackend> ByteDestination for DeviceDestination<'_, B> {
    async fn receive(self, source: &impl ByteSource, report: &mut TransferReport) -> BufResult<(), Self> {
        (self.deliver(source, report).await, self)
    }
}

impl<B: GpuBackend> MessageDestination for DeviceDestination<'_, B> {
    async fn receive_message(
        self,
        endpoint: &TaggedEndpoint,
        tag: u16,
        report: &mut TransferReport,
    ) -> BufResult<(), Self> {
        let result = async {
            let bytes = report.requested_bytes;
            let view = self.prefix(bytes)?;
            if registered_message(endpoint, tag, &view, Direction::Receive, self.options, report).await? {
                return Ok(());
            }
            // One posted receive fills one slot. Claim the destination before
            // consuming the message; a short receive never reaches the GPU.
            let slot = self.pool.slot(bytes)?;
            if bytes == 0 {
                endpoint.stage_message(tag, slot, report).await?;
                return Ok(());
            }
            let (view, permission) = view.lease_write(0..bytes).map_err(io::Error::other)?.into_parts();
            let filled = endpoint.stage_message(tag, slot, report).await?;
            self.upload(filled, view, Rc::new(permission), report).await?;
            Ok(())
        }
        .await;
        (result, self)
    }
}
