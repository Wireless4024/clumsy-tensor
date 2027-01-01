//! Sampled GPU event durations (`fastrace`), optional native activity and
//! device counters (`profiling`, `CLUMSY_TRACE_GPU=activity` or `counters`).
//! The application installs the reporter.

#[cfg(clumsy_gpu_activity)]
pub(crate) mod activity;
#[cfg(feature = "fastrace")]
pub(crate) mod gpu;
#[cfg(feature = "fastrace")]
pub use clumsy_runtime::gpu_trace::{
    Attachment,
    record,
};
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
