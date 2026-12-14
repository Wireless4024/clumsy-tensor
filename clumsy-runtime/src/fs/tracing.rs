//! Logical caller-wait tracing; never physical disk/worker completion timing.
use super::IoCompletion;
use crate::BufResult;
use fastrace::Span;
use std::{
    borrow::Cow,
    future::{
        Future,
        poll_fn,
    },
    io,
    pin::pin,
};

pub(super) struct Info {
    backend: &'static str,
    direction: Option<&'static str>,
    requested_bytes: Option<usize>,
    offset: Option<u64>,
}
impl Info {
    pub(super) fn new(backend: &'static str) -> Self {
        Self {
            backend,
            direction: None,
            requested_bytes: None,
            offset: None,
        }
    }
    pub(super) fn transfer(mut self, direction: &'static str, bytes: usize, offset: u64) -> Self {
        self.direction = Some(direction);
        self.requested_bytes = Some(bytes);
        self.offset = Some(offset);
        self
    }
}

#[derive(Clone, Copy)]
enum Status {
    Cancelled,
    Completed,
    Error(io::ErrorKind),
}
struct Call {
    span: Option<Span>,
    info: Info,
    status: Status,
    completed_bytes: Option<usize>,
    flush: bool,
}
impl Call {
    fn new(name: &'static str, info: Info) -> Self {
        Self {
            span: Some(Span::enter_with_local_parent(name)),
            info,
            status: Status::Cancelled,
            completed_bytes: None,
            flush: name == "storage.flush",
        }
    }
    async fn poll<F: Future>(&self, future: F) -> F::Output {
        let mut future = pin!(future);
        poll_fn(|cx| {
            // This guard ends at the end of each poll, including Pending/unwind.
            let _parent = self.span.as_ref().expect("live I/O trace").set_local_parent();
            future.as_mut().poll(cx)
        })
        .await
    }
    fn finish<T>(&mut self, result: &io::Result<T>, completed: Option<usize>) {
        self.status = match result {
            Ok(_) => Status::Completed,
            Err(error) => Status::Error(error.kind()),
        };
        self.completed_bytes = completed;
    }
}
impl Drop for Call {
    fn drop(&mut self) {
        let Some(span) = self.span.take() else { return };
        // Publish one complete record even when an awaiting future is dropped.
        // Cancellation says only that the caller stopped waiting. Accepted I/O
        // still owns its buffers/permits in the unchanged backend operation table.
        drop(span.with_properties(|| {
            let mut values: Vec<(&'static str, Cow<'static, str>)> = Vec::with_capacity(9);
            values.push(("io.scope", "caller_wait".into()));
            values.push(("io.backend", self.info.backend.into()));
            values.push((
                "io.status",
                match self.status {
                    Status::Cancelled => "cancelled",
                    Status::Completed => "completed",
                    Status::Error(_) => "error",
                }
                .into(),
            ));
            if let Some(direction) = self.info.direction {
                values.push(("io.direction", direction.into()));
            }
            if let Some(bytes) = self.info.requested_bytes {
                values.push(("io.requested_bytes", bytes.to_string().into()));
            }
            if let Some(bytes) = self.completed_bytes {
                values.push(("io.completed_bytes", bytes.to_string().into()));
            }
            if let Some(offset) = self.info.offset {
                values.push(("io.offset", offset.to_string().into()));
            }
            if let Status::Error(kind) = self.status {
                values.push(("io.error_kind", format!("{kind:?}").into()));
            }
            if self.flush {
                values.push(("io.durable", "false".into()));
            }
            values
        }));
    }
}

pub(super) async fn result<T>(
    name: &'static str,
    info: Info,
    future: impl Future<Output = io::Result<T>>,
) -> io::Result<T> {
    let mut call = Call::new(name, info);
    let result = call.poll(future).await;
    call.finish(&result, None);
    result
}

pub(super) async fn buffer<B>(
    name: &'static str,
    info: Info,
    future: impl Future<Output = BufResult<usize, B>>,
) -> BufResult<usize, B> {
    let mut call = Call::new(name, info);
    let (result, buffer) = call.poll(future).await;
    let completed = result.as_ref().ok().copied();
    call.finish(&result, completed);
    (result, buffer)
}

pub(super) async fn exact<K, B>(
    name: &'static str,
    info: Info,
    future: impl Future<Output = IoCompletion<K, B>>,
) -> IoCompletion<K, B> {
    let mut call = Call::new(name, info);
    let completion = call.poll(future).await;
    // This field reports observed partial bytes too; status still distinguishes
    // a failed exact operation (including a failed post-read generation check).
    call.finish(&completion.result, Some(completion.completed_bytes));
    completion
}
