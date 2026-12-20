//! Host tracing, native GPU durations, and application-owned trace summaries.
//!
//! Fastrace spans measure host lifetimes. Native GPU completion spans carry their
//! independently measured duration in the gpu.elapsed_ns property. NVTX/ROCTx
//! annotations are emitted only when the driver's `profiling` feature is enabled
//! with a backend; the same calls are otherwise no-ops.

/// One device-timed batch, not individual-dispatch latency or host API time.
#[derive(Clone, Copy, Debug)]
pub struct DeviceTiming {
    pub elapsed_ms: f64,
    pub repetitions: usize,
    pub method: &'static str,
}
impl DeviceTiming {
    pub fn mean_us(&self) -> f64 {
        self.elapsed_ms * 1000. / self.repetitions as f64
    }
}

#[cfg(feature = "fastrace")]
mod discovery;
#[cfg(feature = "fastrace")]
pub use discovery::{
    DiscoveryCounters,
    discovery_counters,
};

macro_rules! discovery_counter {
    ($name:ident, $field:ident) => {
        #[inline(always)]
        pub(crate) fn $name() {
            #[cfg(feature = "fastrace")]
            discovery::update(|counts| counts.$field += 1);
        }
    };
}
discovery_counter!(catalogue_visited, catalogue_visits);
discovery_counter!(module_looked_up, module_lookups);
discovery_counter!(backend_looked_up, backend_lookups);
discovery_counter!(artifact_looked_up, artifact_lookups);
#[cfg(feature = "backend")]
discovery_counter!(resource_downcast, resource_downcasts);
#[cfg(any(feature = "cuda", feature = "hip"))]
discovery_counter!(entry_resolved, entry_resolutions);
#[cfg(feature = "autotune")]
discovery_counter!(tuning_module_looked_up, tuning_module_lookups);
#[cfg(feature = "autotune")]
discovery_counter!(tuning_family_looked_up, tuning_family_lookups);
#[cfg(feature = "autotune")]
discovery_counter!(tuning_key_constructed, tuning_keys);
#[cfg(feature = "autotune")]
discovery_counter!(tuning_candidates_built, tuning_candidates);
#[cfg(any(feature = "cuda", feature = "hip"))]
discovery_counter!(tuning_fingerprinted, tuning_fingerprints);
#[cfg(feature = "autotune")]
discovery_counter!(tuning_disk_configured, tuning_disk_setups);
#[cfg(feature = "autotune")]
discovery_counter!(tuning_disk_read, tuning_disk_reads);
#[cfg(feature = "autotune")]
discovery_counter!(tuning_disk_written, tuning_disk_writes);
#[cfg(any(feature = "cuda", feature = "hip"))]
discovery_counter!(tuning_timer_created, tuning_timers);
#[cfg(feature = "autotune")]
discovery_counter!(tuning_measured, tuning_measurements);

#[cfg(any(feature = "cuda", feature = "hip"))]
pub use clumsy_gpu_driver::profiling::{
    Span,
    mark,
    range,
};
// Native ranges require a CUDA or HIP backend.
#[cfg(not(any(feature = "cuda", feature = "hip")))]
#[inline(always)]
pub fn range<R>(message: &core::ffi::CStr, payload: u64, work: impl FnOnce() -> R) -> R {
    let _ = (message, payload);
    work()
}
#[cfg(feature = "fastrace")]
pub use clumsy_gpu_driver::profiling::{
    GpuTraceStats,
    drain_gpu,
    gpu_span,
    probe_gpu,
    suppress_gpu,
};
#[cfg(feature = "fastrace")]
pub use fastrace;
#[cfg(feature = "fastrace")]
mod probe;
#[cfg(feature = "fastrace")]
pub use probe::{
    GpuSpanSummary,
    HostSpanSummary,
    MAX_TRACE_KEY_BYTES,
    TRACE_FILE_ENV,
    TraceFileStatus,
    TraceProbe,
    TraceProbeReporter,
    TraceProbeStats,
    TraceSnapshot,
};

// The guard covers synchronous host work only. GPU execution is measured by the
// driver event pair, without extending this span or synchronizing the stream.
#[inline(always)]
#[cfg(any(feature = "cuda", feature = "hip"))]
pub(crate) fn measure<R>(label: &'static str, work: impl FnOnce() -> R) -> R {
    #[cfg(feature = "fastrace")]
    let _span = fastrace::local::LocalSpan::enter_with_local_parent(label);
    #[cfg(not(feature = "fastrace"))]
    let _ = label;
    work()
}
