//! Native graph ownership shared by CUDA and HIP; captured addresses remain external.
use crate::{
    Device,
    Error,
    GpuBackend,
    Result,
    Stream,
};
use alloc::rc::Rc;

impl<B: GpuBackend> Stream<B> {
    /// Finish detached completions on this stream before beginning native capture.
    /// Captured raw launches retain their unsafe lifetime contracts.
    pub fn begin_capture(&self, mode: B::CaptureMode) -> Result<()> {
        // Even querying an earlier event can invalidate capture. A stream
        // synchronization alone doesn't run the tasks that own those events.
        self.finish_queued();
        self.context().bind_to_thread()?;
        unsafe { B::begin_capture(&self.context().native, self.raw(), mode) }
    }
    /// End capture without instantiating or executing the graph.
    pub fn end_capture(&self) -> Result<Graph<B>> {
        self.context().bind_to_thread()?;
        let raw = unsafe { B::end_capture(&self.context().native, self.raw())? };
        Ok(Graph {
            raw,
            device: self.context().clone(),
        })
    }
}
/// RAII for a captured, uninstantiated native graph. It never launches work.
pub struct Graph<B: GpuBackend> {
    raw: B::RawGraph,
    device: Rc<Device<B>>,
}
impl<B: GpuBackend> Drop for Graph<B> {
    fn drop(&mut self) {
        let result = self
            .device
            .bind_raw()
            .and_then(|()| unsafe { B::graph_destroy(&self.device.native, self.raw) });
        if let Err(error) = result {
            self.device.record_err::<()>(Err(error));
            let _ = Rc::into_raw(self.device.clone());
        }
    }
}
impl<B: GpuBackend> Graph<B> {
    /// Instantiate captured commands. Their external buffer lifetimes remain the
    /// caller's responsibility when the executable is launched.
    pub fn instantiate(self) -> Result<ExecutableGraph<B>> {
        self.device.bind_to_thread()?;
        let raw = unsafe { B::graph_instantiate(&self.device.native, self.raw)? };
        Ok(ExecutableGraph { raw, graph: self })
    }
}
/// An instantiated graph owns its graph and device, not arbitrary addresses
/// captured by raw kernels. Execution therefore retains an unsafe contract.
pub struct ExecutableGraph<B: GpuBackend> {
    raw: B::RawGraphExec,
    graph: Graph<B>,
}
impl<B: GpuBackend> ExecutableGraph<B> {
    fn check_stream(&self, stream: &Stream<B>) -> Result<()> {
        if !Rc::ptr_eq(&self.graph.device, stream.context()) {
            return Err(Error::Invalid("graph/stream execution owner mismatch"));
        }
        self.graph.device.bind_to_thread()
    }
    pub fn upload(&self, stream: &Stream<B>) -> Result<()> {
        self.check_stream(stream)?;
        unsafe { B::graph_upload(&self.graph.device.native, self.raw, stream.raw()) }
    }
    /// # Safety
    /// All captured addresses, external modules and host memory must remain valid
    /// through completion; replay must preserve the original kernel contracts.
    pub unsafe fn launch(&self, stream: &Stream<B>) -> Result<()> {
        self.check_stream(stream)?;
        #[cfg(feature = "fastrace")]
        let mut gpu = crate::profiling::gpu_span(stream, "graph", "graph.replay");
        let result = unsafe { B::graph_launch(&self.graph.device.native, self.raw, stream.raw()) };
        #[cfg(feature = "fastrace")]
        if result.is_err() {
            gpu.submission_failed();
        }
        result
    }
}
impl<B: GpuBackend> Drop for ExecutableGraph<B> {
    fn drop(&mut self) {
        let device = &self.graph.device;
        let done = device
            .synchronize_raw()
            .and_then(|()| unsafe { B::graph_exec_destroy(&device.native, self.raw) });
        if let Err(error) = done {
            device.record_err::<()>(Err(error));
            let _ = Rc::into_raw(device.clone());
        }
    }
}
