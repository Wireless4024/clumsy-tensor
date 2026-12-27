//! Browser WebGPU completion comes from promises, not `Device::poll`.
use super::{
    Completion,
    Device,
    Native,
    requested_limits,
};
use crate::artifact::Grants;
use anyhow::{
    Context,
    Result,
    ensure,
};
use futures_channel::oneshot;
use std::{
    io,
    pin::Pin,
    task::{
        Context as TaskContext,
        Poll,
    },
};

impl Device {
    pub(crate) async fn open_browser() -> Result<Self> {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::BROWSER_WEBGPU;
        let instance = wgpu::Instance::new(descriptor);
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .context("request browser WebGPU adapter")?;
        ensure!(
            adapter.get_info().device_type != wgpu::DeviceType::Cpu,
            "WebGPU returned a fallback adapter"
        );
        let (raw, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("clumsy-wgpu"),
                required_limits: requested_limits(&adapter.limits()),
                ..Default::default()
            })
            .await
            .context("request browser WebGPU device")?;
        let grants = Grants {
            features: raw.features(),
            workgroup_bytes: raw.limits().max_compute_workgroup_storage_size,
            ..Default::default()
        };
        Ok(Self::new(Native { raw, queue }, grants, 1, 0))
    }

    /// Register now so later submissions cannot extend this wait. The callback
    /// wakes the caller's executor, even when the future waits in a JS worker.
    pub(crate) fn complete(&self) -> impl Future<Output = Result<()>> + '_ {
        self.completion.flush();
        let done = marker(&self.queue);
        async move {
            done.await.context("WebGPU queue completion callback dropped")?;
            self.check_error()
        }
    }
}

fn marker(queue: &wgpu::Queue) -> oneshot::Receiver<()> {
    let (reply, done) = oneshot::channel();
    queue.on_submitted_work_done(move || {
        let _ = reply.send(());
    });
    done
}

impl Completion {
    pub(super) fn poll_queue(&self, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        let mut drain = self.drain.borrow_mut();
        let done = drain.get_or_insert_with(|| marker(&self.native.as_ref().unwrap().queue));
        std::task::ready!(Pin::new(done).poll(cx)).map_err(io::Error::other)?;
        *drain = None;
        self.clean.set(true);
        Poll::Ready(Ok(()))
    }
}
