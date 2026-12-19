//! Process logging and bounded trace scopes. No model/tensor state is captured
//! by the global logger or reporter; future instrumentation has no Send bound.
#[cfg(any(feature = "logforth", feature = "fastrace"))]
use anyhow::Context;
use anyhow::Result;
use clap::Args;
#[cfg(feature = "fastrace")]
use clumsy_tensor::profiling::{
    self,
    TraceProbe,
    TraceSnapshot,
};
#[cfg(feature = "fastrace")]
use fastrace::future::FutureExt;
use std::future::Future;

#[derive(Args, Default)]
pub(crate) struct Options {
    /// Log directives; overrides RUST_LOG (e.g. clumsy_transformer=debug).
    #[cfg(feature = "logforth")]
    #[arg(long, global = true)]
    log_filter: Option<String>,
    /// Emit local fastrace span records to stderr.
    #[cfg(feature = "fastrace")]
    #[arg(long, global = true)]
    trace: bool,
    /// Summarize host spans and completed CUDA/HIP event durations at shutdown.
    #[cfg(feature = "fastrace")]
    #[arg(long, global = true)]
    trace_summary: bool,
}
#[cfg(feature = "fastrace")]
thread_local! {static TRACING:std::cell::Cell<bool>=const {std::cell::Cell::new(false)};}

pub(crate) struct Guard {
    #[cfg(feature = "fastrace")]
    probe: Option<TraceProbe>,
    #[cfg(feature = "fastrace")]
    summary: bool,
}
pub(crate) fn init(options: &Options) -> Result<Guard> {
    let _ = options;
    #[cfg(not(feature = "fastrace"))]
    if std::env::var_os("CLUMSY_TRACE_FILE").is_some() {
        anyhow::bail!("CLUMSY_TRACE_FILE requires a binary built with the fastrace feature");
    }
    #[cfg(feature = "logforth")]
    {
        let spec = options
            .log_filter
            .clone()
            .or_else(|| std::env::var("RUST_LOG").ok())
            .unwrap_or_else(|| "warn,clumsy_inference=info,clumsy_transformer=info,clumsy_kernels::cuda=info".into());
        let filter = spec
            .parse::<logforth::filter::RustLogFilter>()
            .context("invalid log filter")?;
        logforth::starter_log::builder()
            .dispatch(|dispatch| {
                let dispatch = dispatch.filter(filter);
                #[cfg(feature = "fastrace")]
                let dispatch = dispatch.diagnostic(logforth::diagnostic::FastraceDiagnostic::default());
                let dispatch = dispatch
                    .append(logforth::append::Stderr::default().with_layout(logforth::layout::TextLayout::default()));
                #[cfg(feature = "fastrace")]
                let dispatch = dispatch.append(logforth::append::FastraceEvent::default());
                dispatch
            })
            .try_apply()
            .context("initialize logforth")?;
    }
    #[cfg(feature = "fastrace")]
    let probe = {
        let probe = TraceProbe::from_env(1024).context("initialize raw trace file (CLUMSY_TRACE_FILE)")?;
        if options.trace || options.trace_summary || probe.file_enabled() {
            if options.trace {
                fastrace::set_reporter(
                    probe.reporter(fastrace::collector::ConsoleReporter),
                    fastrace::collector::Config::default(),
                );
            } else {
                fastrace::set_reporter(probe.clone(), fastrace::collector::Config::default());
            }
            TRACING.set(true);
            log::info!("fastrace enabled; collecting host spans and native GPU event durations");
            Some(probe)
        } else {
            None
        }
    };
    Ok(Guard {
        #[cfg(feature = "fastrace")]
        probe,
        #[cfg(feature = "fastrace")]
        summary: options.trace_summary,
    })
}
impl Drop for Guard {
    fn drop(&mut self) {
        log::logger().flush();
        #[cfg(feature = "fastrace")]
        if TRACING.replace(false) {
            // Ready-only: Drop cannot await device work or enter another runtime.
            // Normal device teardown has already reaped completed stream events.
            let gpu = profiling::probe_gpu();
            fastrace::flush();
            if self.summary
                && let Some(probe) = &self.probe
            {
                print_summary(probe.snapshot(), gpu);
                if let Some(file) = probe.file_status() {
                    eprintln!(
                        "Raw trace file: {} written={} affected={} skipped={}",
                        file.path.display(),
                        file.records_written,
                        file.records_affected,
                        file.records_skipped,
                    );
                }
            }
        }
    }
}

/// Only bounded work belongs here: startup, one HTTP request, or one batch tick.
pub(crate) fn trace_sync<T>(name: &'static str, operation: impl FnOnce() -> T) -> T {
    #[cfg(feature = "fastrace")]
    {
        let span = if TRACING.get() {
            fastrace::Span::root(name, fastrace::collector::SpanContext::random())
        } else {
            fastrace::Span::noop()
        };
        let guard = span.set_local_parent();
        let result = operation();
        drop(guard);
        if TRACING.get() {
            profiling::probe_gpu();
        }
        result
    }
    #[cfg(not(feature = "fastrace"))]
    {
        let _ = name;
        operation()
    }
}

/// Only bounded work belongs here: startup, one HTTP request, or one batch tick.
/// in_span restores TLS at every poll; no local-parent guard survives an await.
pub(crate) async fn trace<F: Future>(name: &'static str, future: F) -> F::Output {
    #[cfg(feature = "fastrace")]
    {
        let span = if TRACING.get() {
            fastrace::Span::root(name, fastrace::collector::SpanContext::random())
        } else {
            fastrace::Span::noop()
        };
        let result = future.in_span(span).await;
        if TRACING.get() {
            profiling::probe_gpu();
        }
        result
    }
    #[cfg(not(feature = "fastrace"))]
    {
        let _ = name;
        future.await
    }
}

#[cfg(feature = "fastrace")]
fn print_summary(mut snapshot: TraceSnapshot, gpu: profiling::GpuTraceStats) {
    const ROWS: usize = 20;
    snapshot
        .host
        .sort_by(|a, b| b.total_ns.cmp(&a.total_ns).then(a.name.cmp(&b.name)));
    snapshot
        .gpu
        .sort_by(|a, b| b.total_ns.cmp(&a.total_ns).then(a.operation.cmp(&b.operation)));
    eprintln!("Trace summary (up to {ROWS} groups per table, sorted by total time)");
    eprintln!("Host spans: inclusive lifetimes; nested spans overlap.");
    eprintln!("  count     total ms      mean ms       max ms  operation");
    for row in snapshot.host.iter().take(ROWS) {
        eprintln!(
            "  {:5} {:12.3} {:12.3} {:12.3}  {}",
            row.count,
            row.total_ns as f64 / 1e6,
            row.total_ns as f64 / row.count as f64 / 1e6,
            row.max_ns as f64 / 1e6,
            row.name,
        );
    }
    eprintln!("GPU event time: completed native intervals; overlapping streams are not wall time.");
    if snapshot.gpu.is_empty() {
        eprintln!("  No completed GPU event samples.");
    } else {
        eprintln!("  count     total ms      mean ms       max ms  backend/device/owner/stream kind operation");
        for row in snapshot.gpu.iter().take(ROWS) {
            eprintln!(
                "  {:5} {:12.3} {:12.3} {:12.3}  {}/{}/{}/{} {} {}",
                row.count,
                row.total_ns as f64 / 1e6,
                row.total_ns as f64 / row.count as f64 / 1e6,
                row.max_ns as f64 / 1e6,
                row.backend.as_deref().unwrap_or("?"),
                row.device.as_deref().unwrap_or("?"),
                row.owner.as_deref().unwrap_or("?"),
                row.stream.as_deref().unwrap_or("?"),
                row.kind.as_deref().unwrap_or("?"),
                row.operation,
            );
        }
    }
    eprintln!(
        "Collection: groups={}/{} host_samples={} gpu_samples={} capacity_drops={} oversized_key_drops={} gpu_errors={} missing_elapsed={} invalid_elapsed={}",
        snapshot.host.len() + snapshot.gpu.len(),
        snapshot.max_groups,
        snapshot.stats.host_samples,
        snapshot.stats.gpu_samples,
        snapshot.stats.capacity_drops,
        snapshot.stats.oversized_key_drops,
        snapshot.stats.gpu_errors,
        snapshot.stats.gpu_missing_elapsed,
        snapshot.stats.gpu_invalid_elapsed,
    );
    eprintln!(
        "Native events: pending={} completed={} dropped={} errors={} skipped_capture={}",
        gpu.pending, gpu.completed, gpu.dropped, gpu.errors, gpu.skipped_capture,
    );
}

/// Carries a request's child span through the queue without moving tensor state.
pub(crate) struct RequestSpan {
    #[cfg(feature = "fastrace")]
    span: fastrace::Span,
}
impl RequestSpan {
    pub(crate) fn new(id: &str) -> Self {
        let _ = id;
        Self {
            #[cfg(feature = "fastrace")]
            span: fastrace::Span::enter_with_local_parent("inference.request")
                .with_property(|| ("response_id", id.to_owned())),
        }
    }
    /// Synchronous log/event emission only. Async work uses trace/in_span.
    pub(crate) fn in_scope<T>(&self, operation: impl FnOnce() -> T) -> T {
        #[cfg(feature = "fastrace")]
        let _parent = self.span.set_local_parent();
        operation()
    }
}
