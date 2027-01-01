//! Sampled GPU event durations (`fastrace`) and optional native activity
//! timelines (`profiling`, `CLUMSY_TRACE_GPU=activity`). The application
//! installs the reporter. Only activity records have device start/end times.

#[cfg(clumsy_gpu_activity)]
pub(crate) mod activity;
#[cfg(feature = "fastrace")]
pub(crate) mod gpu;
/// Span name and property keys shared by GPU event producers and trace readers.
/// Values are strings, including decimal quantities. See [`gpu_span`] for units
/// and the distinction between host lifetime and device duration.
#[cfg(feature = "fastrace")]
pub mod record {
    pub const COMPLETION: &str = "gpu.completion";
    pub const ACTIVITY: &str = "gpu.activity";
    pub const CLOCK: &str = "gpu.clock";
    pub const COVERAGE: &str = "gpu.coverage";
    pub const LOSS: &str = "gpu.loss";
    pub const PROVIDER: &str = "gpu.provider";
    pub const SUBMISSION: &str = "gpu.submission";
    pub const CORRELATION: &str = "gpu.correlation";
    pub const CLOCK_ID: &str = "gpu.clock_id";
    pub const START_NS: &str = "gpu.start_ns";
    pub const END_NS: &str = "gpu.end_ns";
    pub const START_UNIX_NS: &str = "gpu.start_unix_ns";
    pub const END_UNIX_NS: &str = "gpu.end_unix_ns";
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

pub(crate) enum Direction {
    H2D,
    D2H,
    #[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
    D2D,
}

// Keep the timing guard strictly around the native submission. In particular,
// neither a transfer completion event nor its blocking wait belongs inside it.
#[inline]
pub(crate) fn copy<B: crate::GpuBackend>(
    stream: &crate::Stream<B>,
    direction: Direction,
    bytes: usize,
    submit: impl FnOnce() -> crate::Result<()>,
) -> crate::Result<()> {
    #[cfg(feature = "fastrace")]
    let mut gpu = gpu::copy_span(stream, direction, bytes);
    #[cfg(not(feature = "fastrace"))]
    let _ = (stream, direction, bytes);
    let result = submit();
    #[cfg(feature = "fastrace")]
    if result.is_err() {
        gpu.submission_failed();
    }
    result
}
