use std::future::Future;

/// Run local Tensor work on Clumsy's runtime, with optional trace boundaries.
///
/// The future and its output may borrow local data and do not need `Send` or
/// `'static`. Runtime selection, task cancellation and owned-I/O shutdown follow
/// [`clumsy_runtime::block_on`]. Inside an asynchronous executor, use
/// [`clumsy_runtime::nested`] instead of blocking its thread.
///
/// With `fastrace`, this enters a `clumsy_tensor::block_on` child of the current
/// local parent, preserving its sampling decision, or creates a root when no
/// parent exists. The parent is installed only during each future poll. After
/// runtime teardown it collects ready GPU intervals and flushes fastrace with
/// `clumsy_runtime::gang::flush_spans_when_done`, which waits until the trace
/// is written except in a process that a launcher seated as a member of a
/// gang. A workload panic still propagates; tracing cleanup during unwinding
/// is best effort and does not replace that panic.
///
/// Applications enable `fastrace/enable` and install their reporter explicitly,
/// for example a `profiling::TraceProbe::from_env` clone. This function neither
/// replaces a reporter nor reads `CLUMSY_TRACE_FILE` itself. Without the feature
/// it delegates directly to the same runtime.
///
/// Ready-only collection does not wait for outstanding GPU work or finish graph
/// capture. For a complete finite GPU recording, close submission guards and
/// finish capture, then await `profiling::drain_gpu()` inside the async block
/// while its device owners are alive. A caller-owned outer trace root must also
/// finish before its records can be reported. Separately spawned tasks need
/// their own trace-context propagation.
///
/// Use the automatic root for bounded work. Fastrace retains an active trace
/// until its root finishes; a never-ending service loop can accumulate records.
/// Services should use the runtime entrypoints with separate request or batch
/// trace roots, as the inference server does.
///
/// ```
/// use clumsy_tensor::{Tensor, block_on};
/// let values = [1f32, 2., 3.];
/// let result = block_on(async {
///     let value = Tensor::from_slice(&values, &[3])?;
///     value.add(&value).await
/// })?;
/// assert_eq!(result.as_slice::<f32>()?, &[2., 4., 6.]);
/// # Ok::<(), clumsy_tensor::Error>(())
/// ```
#[inline]
pub fn block_on<F: Future>(future: F) -> F::Output {
    #[cfg(feature = "fastrace")]
    let _flush = FlushOnExit;
    #[cfg(feature = "fastrace")]
    let future = {
        use fastrace::{
            Span,
            collector::SpanContext,
            future::FutureExt,
        };
        let span = if SpanContext::current_local_parent().is_some() {
            Span::enter_with_local_parent("clumsy_tensor::block_on")
        } else {
            Span::root("clumsy_tensor::block_on", SpanContext::random())
        };
        future.in_span(span)
    };
    clumsy_runtime::block_on(future)
}

#[cfg(feature = "fastrace")]
struct FlushOnExit;

#[cfg(feature = "fastrace")]
impl Drop for FlushOnExit {
    fn drop(&mut self) {
        // This guard outlives Runtime::block_on, including cancellation and its
        // safety drain. No async drain extends the lifetime of detached tasks.
        use clumsy_runtime::gang::flush_spans_when_done;
        if std::thread::panicking() {
            let _ = std::panic::catch_unwind(crate::profiling::probe_gpu);
            let _ = std::panic::catch_unwind(flush_spans_when_done);
        } else {
            crate::profiling::probe_gpu();
            flush_spans_when_done();
        }
    }
}
