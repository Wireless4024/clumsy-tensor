//! Owned host observation of a transfer, independent of GPU event timing.
use crate::Error;
use alloc::{
    borrow::Cow,
    string::ToString,
    vec::Vec,
};
use fastrace::Span;

pub(crate) struct TransferWait {
    span: Span,
    backend: &'static str,
    device: usize,
    direction: &'static str,
    bytes: usize,
}
impl TransferWait {
    pub(crate) fn new(backend: &'static str, device: usize, direction: &'static str, bytes: usize) -> Option<Self> {
        if !fastrace::collector::SpanContext::current_local_parent().is_some_and(|parent| parent.sampled) {
            return None;
        }
        Some(Self {
            span: Span::enter_with_local_parent("gpu.transfer.wait"),
            backend,
            device,
            direction,
            bytes,
        })
    }
    pub(crate) fn finish(
        self,
        status: &'static str,
        cleanup: &'static str,
        error: Option<&Error>,
        cleanup_error: Option<&Error>,
    ) {
        let Self {
            span,
            backend,
            device,
            direction,
            bytes,
        } = self;
        drop(span.with_properties(|| {
            let mut properties: Vec<(&'static str, Cow<'static, str>)> = Vec::with_capacity(11);
            properties.push(("io.backend", backend.into()));
            properties.push(("io.device", device.to_string().into()));
            properties.push(("io.direction", direction.into()));
            properties.push(("io.scope", "caller_wait".into()));
            properties.push(("io.requested_bytes", bytes.to_string().into()));
            properties.push(("io.status", status.into()));
            properties.push(("io.cleanup", cleanup.into()));
            if status == "completed" {
                properties.push(("io.completed_bytes", bytes.to_string().into()));
            }
            if let Some(error) = error {
                properties.push(("io.error", error.to_string().into()));
            }
            if let Some(error) = cleanup_error {
                properties.push(("io.cleanup_error", error.to_string().into()));
            }
            properties
        }));
    }
}
