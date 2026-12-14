//! A message is not a seekable region. The peer and tag are borrowed for
//! one operation, never synthesized into a series of positional reads.
use super::TaggedEndpoint;
use crate::{
    BufResult,
    IoBufMut,
    buf::ReadBuffers,
    transfer::{
        ByteSource,
        TransferCompletion,
        TransferReport,
    },
};
use std::io;

/// An exact, one-message input. Check capacity before consuming the message.
/// Retain all provider-accessible storage through completion and never post
/// another receive on a short message, cancellation or transport failure.
pub trait MessageDestination: Sized {
    fn receive_message(
        self,
        endpoint: &TaggedEndpoint,
        tag: u64,
        report: &mut TransferReport,
    ) -> impl Future<Output = BufResult<(), Self>>;
}

impl TaggedEndpoint {
    /// Validate the negotiated bounds before preparing a message payload.
    pub fn check_message(&self, tag: u64, bytes: usize) -> io::Result<()> {
        self.check_tag(tag)?;
        if bytes > self.max_message() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "message exceeds negotiated maximum",
            ));
        }
        Ok(())
    }

    /// Send one exact source extent using one reusable slot. Even an empty
    /// source sends a message. Success means local completion, not a peer ACK.
    pub async fn send_from<S: ByteSource>(
        &self,
        tag: u64,
        source: S,
        buffers: &ReadBuffers,
    ) -> TransferCompletion<S, ()> {
        let bytes = source.byte_len();
        let mut report = TransferReport {
            requested_bytes: bytes,
            ..Default::default()
        };
        let result = async {
            self.check_message(tag, bytes)?;
            let slot = report.stage(&source, buffers.acquire(bytes)?).await?;
            self.send_tagged(tag, slot).await.0?;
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

    /// Consume one message of exactly `bytes`, including zero-length messages.
    /// An error can follow consumption or modification of a destination
    /// prefix, including registered device bytes. Never retry to fill it.
    pub async fn recv_into<D: MessageDestination>(
        &self,
        tag: u64,
        bytes: usize,
        destination: D,
    ) -> TransferCompletion<(), D> {
        let mut report = TransferReport {
            requested_bytes: bytes,
            ..Default::default()
        };
        let (result, destination) = match self.check_message(tag, bytes) {
            Ok(()) => destination.receive_message(self, tag, &mut report).await,
            Err(e) => (Err(e), destination),
        };
        let result = result.and_then(|()| exact(report.completed_bytes, bytes));
        TransferCompletion {
            source: (),
            destination,
            report,
            result,
        }
    }

    /// Receive into an intermediate slot. Only a complete message can be
    /// forwarded. Partial progress is staging, not delivery to the final owner.
    pub async fn stage_message<B: IoBufMut>(&self, tag: u64, slot: B, report: &mut TransferReport) -> io::Result<B> {
        let done = self.recv_into(tag, report.requested_bytes, slot).await;
        report.staged_bytes = done.report.completed_bytes;
        done.result?;
        Ok(done.destination)
    }
}

pub(super) fn exact(count: usize, expected: usize) -> io::Result<()> {
    if count != expected {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "tagged message length mismatch",
        ));
    }
    Ok(())
}

impl<B: IoBufMut> MessageDestination for B {
    async fn receive_message(
        mut self,
        endpoint: &TaggedEndpoint,
        tag: u64,
        report: &mut TransferReport,
    ) -> BufResult<(), Self> {
        let bytes = report.requested_bytes;
        if bytes > self.bytes_total() {
            return (Err(io::ErrorKind::InvalidInput.into()), self);
        }
        let (read, view) = endpoint
            .recv_counted(tag, self.slice_mut(..bytes), &mut report.completed_bytes)
            .await;
        (read.map(drop), view.into_inner())
    }
}
