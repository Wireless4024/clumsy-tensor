//! Sampled GPU event durations. Both `fastrace` and `profiling` use the driver's
//! CUDA/HIP event ABI. Stream intervals are properties of host spans, not
//! timestamps aligned to the host clock. The application owns collection.

#[cfg(feature = "fastrace")]
pub(crate) mod gpu;
/// Span name and property keys shared by GPU event producers and trace readers.
/// Values are strings, including decimal quantities. See [`gpu_span`] for units
/// and the distinction between host lifetime and device duration.
#[cfg(feature = "fastrace")]
pub mod record {
    pub const COMPLETION: &str = "gpu.completion";
    pub const BACKEND: &str = "gpu.backend";
    pub const DEVICE: &str = "gpu.device";
    pub const OWNER: &str = "gpu.owner";
    pub const STREAM: &str = "gpu.stream";
    pub const OPERATION: &str = "gpu.operation";
    pub const KIND: &str = "gpu.kind";
    pub const DIRECTION: &str = "gpu.direction";
    pub const BYTES: &str = "gpu.bytes";
    pub const STATUS: &str = "gpu.status";
    pub const ERROR: &str = "gpu.error";
    pub const ELAPSED_NS: &str = "gpu.elapsed_ns";
}
#[cfg(all(feature = "fastrace", any(feature = "cuda", feature = "hip", test)))]
pub(crate) mod transfer;
#[cfg(all(feature = "fastrace", test))]
pub(crate) static TEST_REPORTER: std::sync::Mutex<()> = std::sync::Mutex::new(());
#[cfg(feature = "fastrace")]
pub use gpu::{
    GpuSample,
    GpuSpan,
    GpuSuppression,
    GpuTraceQueue,
    GpuTraceStats,
    drain_gpu,
    gpu_span,
    probe_gpu,
    suppress_gpu,
};

// Keep the timing guard strictly around the native submission. In particular,
// neither a transfer completion event nor its blocking wait belongs inside it.
#[inline]
pub(crate) fn copy<B: crate::GpuBackend>(
    stream: &crate::Stream<B>,
    upload: bool,
    bytes: usize,
    submit: impl FnOnce() -> crate::Result<()>,
) -> crate::Result<()> {
    #[cfg(feature = "fastrace")]
    let mut gpu = gpu::copy_span(stream, upload, bytes);
    #[cfg(not(feature = "fastrace"))]
    let _ = (stream, upload, bytes);
    let result = submit();
    #[cfg(feature = "fastrace")]
    if result.is_err() {
        gpu.submission_failed();
    }
    result
}
