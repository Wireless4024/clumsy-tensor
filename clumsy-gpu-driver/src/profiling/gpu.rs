//! Local, bounded event timing. Native handles remain inside their stream owner.
use super::record;
use crate::{
    Device,
    Error,
    GpuBackend,
    Result,
    Stream,
};
use alloc::{
    borrow::Cow,
    collections::VecDeque,
    rc::{
        Rc,
        Weak,
    },
    string::ToString,
    vec::Vec,
};
use core::{
    cell::{
        Cell,
        RefCell,
    },
    marker::PhantomData,
    sync::atomic::{
        AtomicU64,
        Ordering,
    },
};
use fastrace::{
    Span as TraceSpan,
    collector::SpanContext,
};

const PAIR_LIMIT: usize = 256;

/// A snapshot of this host thread's GPU tracing collector.
///
/// Counters are cumulative for the lifetime of the thread. `pending` counts
/// closed intervals still waiting for device completion on live streams; a
/// retained [`GpuSpan`] has not closed its interval yet and is not included.
/// Suppressed work and absent/unsampled parents do not increment these counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuTraceStats {
    pub pending: usize,
    /// Successfully reaped device intervals, even if a reporter later drops them.
    pub completed: u64,
    /// Samples skipped because the bounded event pool was full or busy.
    pub dropped: u64,
    /// Failed timing operations or unfinished timing scopes at stream teardown.
    pub errors: u64,
    /// Samples skipped because their stream was in native graph capture.
    pub skipped_capture: u64,
}

std::thread_local! {
    static STREAMS: RefCell<Vec<Weak<dyn Probe>>> = const { RefCell::new(Vec::new()) };
    static COUNTERS: Cell<GpuTraceStats> = const { Cell::new(GpuTraceStats {
        pending: 0, completed: 0, dropped: 0, errors: 0, skipped_capture: 0,
    }) };
    static SUPPRESSED: Cell<usize> = const { Cell::new(0) };
}

fn count(update: impl FnOnce(&mut GpuTraceStats)) {
    // Destructors may run while thread-local storage is being torn down.
    let _ = COUNTERS.try_with(|counter| {
        let mut value = counter.get();
        update(&mut value);
        counter.set(value);
    });
}

pub(crate) fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Disable GPU timing on this thread for a synchronous scope.
///
/// Use around benchmarking or autotuning so inserted timing events cannot alter
/// the measured operation. Nesting is supported. This guard must not cross an
/// `.await`: suppression would also affect unrelated tasks on the same thread.
/// Existing queued samples remain available to [`probe_gpu`].
#[must_use = "retain the guard for the synchronous scope being suppressed"]
pub fn suppress_gpu() -> GpuSuppression {
    let active = SUPPRESSED
        .try_with(|depth| match depth.get().checked_add(1) {
            Some(next) => {
                depth.set(next);
                true
            }
            None => false,
        })
        .unwrap_or(false);
    GpuSuppression {
        active,
        _local: PhantomData,
    }
}

/// A local, nestable synchronous GPU-timing suppression guard.
pub struct GpuSuppression {
    active: bool,
    _local: PhantomData<Rc<()>>,
}
impl Drop for GpuSuppression {
    fn drop(&mut self) {
        if self.active {
            let _ = SUPPRESSED.try_with(|depth| depth.set(depth.get().saturating_sub(1)));
        }
    }
}

fn enabled() -> bool {
    SUPPRESSED.try_with(|depth| depth.get() == 0).unwrap_or(false)
        && SpanContext::current_local_parent().is_some_and(|parent| parent.sampled)
}

/// Bracket a synchronous GPU submission on a stream with native timing events.
///
/// A sampled local fastrace parent is required. Without one, or while suppressed,
/// this makes no native calls and allocates no events. Native graph capture is
/// skipped. Each stream retains at most 256 event pairs; a full pool skips a
/// sample without waiting or delaying the submitted computation.
///
/// Drop closes the device interval and queues it for ready-only collection; it
/// never synchronizes. Keep the guard around enqueueing only, and do not start
/// native graph capture or suspend a task while it is retained. It borrows the
/// stream and cannot move to another host thread.
///
/// Completed child spans are named `gpu.completion`. `gpu.elapsed_ns` is a native
/// event interval expressed in nanoseconds, not nanosecond precision or isolated
/// kernel execution time. Stream scheduling gaps and contention can be included.
/// The host span's own duration is enqueue-to-reap time, not GPU execution time.
/// Other properties are `gpu.backend`, `gpu.device`, `gpu.owner`, `gpu.stream`,
/// `gpu.operation`, `gpu.kind`, and `gpu.status` (`completed` or `error`). Errors
/// carry `gpu.error` and omit `gpu.elapsed_ns` rather than reporting zero.
/// Built-in copy records use `gpu.kind=transfer`, `gpu.operation=copy.h2d`,
/// `copy.d2h` or `copy.d2d`, `gpu.direction` and `gpu.bytes` for the submitted
/// extent. A staged device-to-device copy has separate host transfer legs.
/// Zero-byte transfers do not insert timing events. Dropping a transfer waiter
/// does not cancel its already-submitted GPU interval.
///
/// Close guards, call [`drain_gpu`], and flush fastrace when all GPU durations
/// must reach the reporter. The trace root may already have finished: completed
/// child records retain their original trace and parent IDs. Keeping the root
/// open until draining can make grouping easier for external reporters. Merely
/// flushing fastrace does not poll GPU events. With `profiling` and
/// `CLUMSY_TRACE_GPU=activity` or `counters`, guards also bracket an external correlation
/// ID. Drop nested guards in reverse order. The provider reports actual
/// execution intervals separately as `gpu.activity` under the same parent.
/// Counter samples are independent device intervals, not children of this span.
#[must_use = "retain the guard until the GPU operation has been enqueued"]
pub fn gpu_span<'a, B: GpuBackend>(
    stream: &'a Stream<B>,
    kind: &'static str,
    operation: &'static str,
) -> GpuSpan<'a, B> {
    span(stream, kind, operation, None)
}

pub(crate) fn copy_span<B: GpuBackend>(
    stream: &Stream<B>,
    direction: super::Direction,
    bytes: usize,
) -> GpuSpan<'_, B> {
    let (direction, operation) = match direction {
        super::Direction::H2D => ("h2d", "copy.h2d"),
        super::Direction::D2H => ("d2h", "copy.d2h"),
        #[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
        super::Direction::D2D => ("d2d", "copy.d2d"),
    };
    span(stream, "transfer", operation, Some(Transfer { direction, bytes }))
}

fn span<'a, B: GpuBackend>(
    stream: &'a Stream<B>,
    kind: &'static str,
    operation: &'static str,
    transfer: Option<Transfer>,
) -> GpuSpan<'a, B> {
    let mut guard = GpuSpan {
        stream,
        #[cfg(clumsy_gpu_activity)]
        correlation: None,
        slot: None,
        failed: false,
    };
    if transfer.is_some_and(|transfer| transfer.bytes == 0) || !enabled() {
        return guard;
    }
    let io = NativeEvents::new(stream);
    let captured = io.bind().and_then(|()| io.capturing());
    match captured {
        Ok(true) => {
            count(|stats| stats.skipped_capture = stats.skipped_capture.saturating_add(1));
            return guard;
        }
        Err(_) => {
            count(|stats| stats.errors = stats.errors.saturating_add(1));
            return guard;
        }
        Ok(false) => {}
    }
    let Ok(mut state) = stream.trace.try_borrow_mut() else {
        count(|stats| stats.dropped = stats.dropped.saturating_add(1));
        return guard;
    };
    state.reap(&io);
    #[cfg(clumsy_gpu_activity)]
    let submission = super::activity::prepare(B::BACKEND, state.metadata, operation);
    guard.slot = state.start_with_transfer(&io, kind, operation, transfer);
    #[cfg(clumsy_gpu_activity)]
    if let Some(submission) = submission {
        guard.correlation = submission.push();
        if let Some(index) = guard.slot
            && let Some(sample) = &mut state.slots[index].sample
        {
            sample.submission = guard.correlation.as_ref().map(|guard| guard.id);
        }
    }
    guard
}

/// A local GPU enqueue interval. Dropping it queues timing without waiting.
pub struct GpuSpan<'a, B: GpuBackend> {
    stream: &'a Stream<B>,
    #[cfg(clumsy_gpu_activity)]
    correlation: Option<super::activity::Correlation>,
    slot: Option<usize>,
    failed: bool,
}
impl<B: GpuBackend> GpuSpan<'_, B> {
    /// Mark a rejected native submission without changing its returned error.
    ///
    /// The timing events remain owned until ready, then the trace reports an
    /// error with no elapsed duration. This does not cancel submitted GPU work.
    pub fn submission_failed(&mut self) {
        self.failed = true;
    }
}
impl<B: GpuBackend> Drop for GpuSpan<'_, B> {
    fn drop(&mut self) {
        #[cfg(clumsy_gpu_activity)]
        drop(self.correlation.take());
        let Some(index) = self.slot.take() else { return };
        let Ok(mut state) = self.stream.trace.try_borrow_mut() else {
            // Leave the slot owned by the stream; teardown can retire it safely.
            // Never panic from the guard or free a potentially queued event.
            count(|stats| stats.errors = stats.errors.saturating_add(1));
            return;
        };
        let io = NativeEvents::new(self.stream);
        if let Some(sample) = state.slots[index].sample.as_mut() {
            sample.failed = self.failed;
        }
        match io.bind().and_then(|()| io.capturing()) {
            Ok(false) => state.end(&io, index),
            Ok(true) => state.fail(
                index,
                Error::Unsupported("GPU timing scope crossed native graph capture"),
            ),
            Err(error) => {
                state.fail(index, error);
            }
        }
    }
}

trait Probe {
    fn probe(&self) -> usize;
}
impl<B: GpuBackend> Probe for Stream<B> {
    fn probe(&self) -> usize {
        let Ok(mut state) = self.trace.try_borrow_mut() else {
            return 0;
        };
        if state.pending.is_empty() {
            return 0;
        }
        let io = NativeEvents::new(self);
        match io.bind().and_then(|()| io.capturing()) {
            Ok(false) => state.reap(&io),
            Ok(true) => {}
            Err(error) => {
                state.fail_pending(error);
            }
        }
        state.pending.len()
    }
}

pub(crate) fn register<B: GpuBackend>(stream: &Rc<Stream<B>>) {
    let erased: Rc<dyn Probe> = stream.clone();
    let _ = STREAMS.try_with(|streams| {
        let Ok(mut streams) = streams.try_borrow_mut() else {
            return;
        };
        streams.retain(|stream| stream.strong_count() != 0);
        streams.push(Rc::downgrade(&erased));
    });
}

/// Reap ready GPU intervals on this thread without synchronizing any device.
///
/// A pass visits each live registered stream and at most its 256 queued pairs.
/// Stream-ordered events stop the pass at the first pending pair. Empty streams
/// need no native calls; streams currently capturing are left untouched. The
/// registry holds weak references and cannot keep devices or streams alive.
/// With `CLUMSY_TRACE_GPU=counters`, a probe can also service process-wide
/// samplers even if this thread has no streams. HIP waits for the SDK's
/// counter read, not for application stream completion.
pub fn probe_gpu() -> GpuTraceStats {
    #[cfg(clumsy_gpu_activity)]
    super::activity::report_ready();
    let pending = STREAMS
        .try_with(|streams| {
            let Ok(mut streams) = streams.try_borrow_mut() else {
                return 0;
            };
            let mut pending = 0usize;
            streams.retain(|weak| {
                let Some(stream) = weak.upgrade() else { return false };
                pending = pending.saturating_add(stream.probe());
                true
            });
            pending
        })
        .unwrap_or(0);
    let mut stats = COUNTERS.try_with(Cell::get).unwrap_or_default();
    stats.pending = pending;
    stats
}

/// Reap this thread's closed GPU intervals, yielding between ready-only passes.
///
/// Drop submission guards and finish native graph capture first. This actively
/// polls, has no timeout, and does not synchronize a device or require Clumsy's
/// executor. Cancellation leaves pending events in their owning streams for a
/// later probe or normal stream teardown. Call `fastrace::flush()` afterward to
/// deliver completed spans. Late completions keep their original parent IDs
/// even if their trace root was already closed and reported.
///
/// The future is local: native event handles never cross a host thread. In
/// activity mode a final provider buffer flush collects completed records
/// process-wide, not a device fence or a drain of other threads' queues.
pub async fn drain_gpu() -> GpuTraceStats {
    let local = PhantomData::<Rc<()>>;
    loop {
        let stats = probe_gpu();
        if stats.pending == 0 {
            #[cfg(clumsy_gpu_activity)]
            super::activity::flush();
            let _ = local;
            return stats;
        }
        clumsy_runtime::yield_now().await;
        // Keep the local-thread marker across the suspension point.
        core::hint::black_box(&local);
    }
}

/// Process-local identities shared by all timing records from one device queue.
#[derive(Clone, Copy)]
pub struct GpuTraceQueue {
    pub(super) backend: &'static str,
    pub(super) device: usize,
    pub(super) owner: u64,
    pub(super) stream: u64,
}
impl GpuTraceQueue {
    /// Assign a new execution owner and its single stream to a provider queue.
    pub fn new(backend: &'static str, device: usize) -> Self {
        Self {
            backend,
            device,
            owner: next_id(),
            stream: next_id(),
        }
    }
}

/// An owned completion span for a provider that collects its own device timestamps.
/// Unlike driver events, these samples are not polled by [`probe_gpu`].
pub struct GpuSample {
    span: TraceSpan,
    #[cfg(clumsy_gpu_activity)]
    submission: Option<u64>,
    kind: &'static str,
    operation: &'static str,
    failed: bool,
    transfer: Option<Transfer>,
}
#[derive(Clone, Copy)]
struct Transfer {
    direction: &'static str,
    bytes: usize,
}
impl GpuSample {
    /// Capture the sampled parent at enqueue, respecting [`suppress_gpu`].
    pub fn kernel(operation: &'static str) -> Option<Self> {
        enabled().then(|| Self::new("kernel", operation, None))
    }

    fn new(kind: &'static str, operation: &'static str, transfer: Option<Transfer>) -> Self {
        Self {
            span: TraceSpan::enter_with_local_parent(record::COMPLETION),
            #[cfg(clumsy_gpu_activity)]
            submission: None,
            kind,
            operation,
            failed: false,
            transfer,
        }
    }

    /// Report the device interval in nanoseconds, or its error, on the original span.
    pub fn finish(self, metadata: GpuTraceQueue, elapsed: Result<u64>) {
        let Self {
            span,
            #[cfg(clumsy_gpu_activity)]
            submission,
            kind,
            operation,
            transfer,
            ..
        } = self;
        // Consume the ordinary child span. add_properties would emit a separate
        // property-only record that late reporters could see without its span.
        drop(span.with_properties(|| {
            let mut properties: Vec<(&'static str, Cow<'static, str>)> = Vec::with_capacity(11);
            properties.push((record::BACKEND, metadata.backend.into()));
            properties.push((record::DEVICE, metadata.device.to_string().into()));
            properties.push((record::OWNER, metadata.owner.to_string().into()));
            properties.push((record::STREAM, metadata.stream.to_string().into()));
            properties.push((record::OPERATION, operation.into()));
            properties.push((record::KIND, kind.into()));
            #[cfg(clumsy_gpu_activity)]
            if let Some(id) = submission {
                properties.push((record::SUBMISSION, id.to_string().into()));
            }
            if let Some(transfer) = transfer {
                properties.push((record::DIRECTION, transfer.direction.into()));
                properties.push((record::BYTES, transfer.bytes.to_string().into()));
            }
            match elapsed {
                Ok(ns) => {
                    properties.push((record::STATUS, "completed".into()));
                    properties.push((record::ELAPSED_NS, ns.to_string().into()));
                }
                Err(error) => {
                    properties.push((record::STATUS, "error".into()));
                    properties.push((record::ERROR, error.to_string().into()));
                }
            }
            properties
        }));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Idle,
    Recording,
    Pending,
    Retired,
}
struct Slot<E> {
    // Partial allocation is retained as well, so even failed cleanup has an owner.
    events: [Option<E>; 2],
    sample: Option<GpuSample>,
    phase: Phase,
}

pub(crate) struct GpuState<E: Copy> {
    metadata: GpuTraceQueue,
    slots: Vec<Slot<E>>,
    free: Vec<usize>,
    pending: VecDeque<usize>,
}
impl<E: Copy> GpuState<E> {
    pub(crate) fn new(backend: &'static str, device: usize, owner: u64) -> Self {
        Self {
            metadata: GpuTraceQueue {
                backend,
                device,
                owner,
                stream: next_id(),
            },
            slots: Vec::new(),
            free: Vec::new(),
            pending: VecDeque::new(),
        }
    }
    #[cfg(test)]
    fn start(&mut self, io: &impl EventOps<Event = E>, kind: &'static str, operation: &'static str) -> Option<usize> {
        self.start_with_transfer(io, kind, operation, None)
    }
    fn start_with_transfer(
        &mut self,
        io: &impl EventOps<Event = E>,
        kind: &'static str,
        operation: &'static str,
        transfer: Option<Transfer>,
    ) -> Option<usize> {
        let index = if let Some(index) = self.free.pop() {
            index
        } else {
            if self.slots.len() == PAIR_LIMIT {
                count(|stats| stats.dropped = stats.dropped.saturating_add(1));
                return None;
            }
            self.slots.push(Slot {
                events: [None; 2],
                sample: None,
                phase: Phase::Idle,
            });
            self.slots.len() - 1
        };
        let slot = &mut self.slots[index];
        slot.sample = Some(GpuSample::new(kind, operation, transfer));
        let started = (|| {
            for event in &mut slot.events {
                if event.is_none() {
                    *event = Some(io.create()?);
                }
            }
            io.record(slot.events[0].expect("allocated start event"))
        })();
        if let Err(error) = started {
            self.fail(index, error);
            return None;
        }
        slot.phase = Phase::Recording;
        Some(index)
    }
    fn end(&mut self, io: &impl EventOps<Event = E>, index: usize) {
        let slot = &mut self.slots[index];
        let Some(end) = slot.events[1] else {
            self.fail(index, Error::Invalid("GPU timing end event is missing"));
            return;
        };
        if let Err(error) = io.record(end) {
            self.fail(index, error);
            return;
        }
        slot.phase = Phase::Pending;
        self.pending.push_back(index);
    }
    fn fail(&mut self, index: usize, error: Error) {
        let slot = &mut self.slots[index];
        slot.phase = Phase::Retired;
        if let Some(sample) = slot.sample.take() {
            sample.finish(self.metadata, Err(error));
            count(|stats| stats.errors = stats.errors.saturating_add(1));
        }
    }
    fn fail_pending(&mut self, error: Error) {
        while let Some(index) = self.pending.pop_front() {
            self.fail(index, error.clone());
        }
    }
    fn reap(&mut self, io: &impl EventOps<Event = E>) {
        // End markers are enqueued in this order on one stream. A pending head
        // means later pairs cannot be reused; avoid scanning all pending events.
        for _ in 0..self.pending.len() {
            let Some(&index) = self.pending.front() else { break };
            let [Some(start), Some(end)] = self.slots[index].events else {
                self.pending.pop_front();
                self.fail(index, Error::Invalid("GPU timing pair is incomplete"));
                continue;
            };
            let ready = (|| {
                let start_ready = io.query(start)?;
                let end_ready = io.query(end)?;
                Ok(start_ready && end_ready)
            })();
            match ready {
                Ok(false) => break,
                Ok(true) => {
                    self.pending.pop_front();
                    if self.slots[index].sample.as_ref().is_some_and(|sample| sample.failed) {
                        if let Some(sample) = self.slots[index].sample.take() {
                            sample.finish(self.metadata, Err(Error::Invalid("GPU operation submission failed")));
                            count(|stats| stats.errors = stats.errors.saturating_add(1));
                        }
                        self.slots[index].phase = Phase::Idle;
                        self.free.push(index);
                        continue;
                    }
                    let measured = io.elapsed(start, end);
                    match measured.and_then(elapsed_ns) {
                        Ok(ns) => {
                            let slot = &mut self.slots[index];
                            if let Some(sample) = slot.sample.take() {
                                sample.finish(self.metadata, Ok(ns));
                                count(|stats| stats.completed = stats.completed.saturating_add(1));
                            }
                            slot.phase = Phase::Idle;
                            self.free.push(index);
                        }
                        Err(error) => self.fail(index, error),
                    }
                }
                Err(error) => {
                    self.pending.pop_front();
                    self.fail(index, error);
                }
            }
        }
    }
    fn close(&mut self, io: &impl EventOps<Event = E>, done: &Result<()>) -> bool {
        if let Err(error) = done {
            self.fail_pending(error.clone());
            for index in 0..self.slots.len() {
                self.fail(index, error.clone());
            }
            // Stream::drop retains its device on this branch. Raw handles are
            // deliberately not destroyed after uncertain bind/completion.
            return false;
        }
        self.reap(io);
        self.fail_pending(Error::Invalid("GPU event remained pending after stream completion"));
        let mut retain_owner = false;
        for index in 0..self.slots.len() {
            self.fail(index, Error::Invalid("GPU timing scope was not closed"));
            for event in self.slots[index].events.iter_mut().filter_map(Option::take) {
                if io.destroy(event).is_err() {
                    count(|stats| stats.errors = stats.errors.saturating_add(1));
                    retain_owner = true;
                }
            }
        }
        retain_owner
    }
}

fn elapsed_ns(ms: f32) -> Result<u64> {
    let ns = f64::from(ms) * 1_000_000.0;
    if !ns.is_finite() || ns < 0.0 || ns >= u64::MAX as f64 {
        Err(Error::Invalid("GPU timing returned an invalid elapsed duration"))
    } else {
        Ok(ns as u64)
    }
}

// A narrow, private seam keeps queue ownership and failure tests independent of
// a GPU SDK. Production implementations always use the stream's native owner.
trait EventOps {
    type Event: Copy;
    fn create(&self) -> Result<Self::Event>;
    fn record(&self, event: Self::Event) -> Result<()>;
    fn query(&self, event: Self::Event) -> Result<bool>;
    fn elapsed(&self, start: Self::Event, end: Self::Event) -> Result<f32>;
    fn destroy(&self, event: Self::Event) -> Result<()>;
}
struct NativeEvents<'a, B: GpuBackend> {
    device: &'a Device<B>,
    stream: B::RawStream,
}
impl<'a, B: GpuBackend> NativeEvents<'a, B> {
    fn new(stream: &'a Stream<B>) -> Self {
        Self {
            device: stream.context(),
            stream: stream.raw(),
        }
    }
    fn bind(&self) -> Result<()> {
        // Profiling must not consume a deferred error intended for the caller.
        self.device.bind_raw()
    }
    fn capturing(&self) -> Result<bool> {
        unsafe { B::capturing(&self.device.native, self.stream) }
    }
}
impl<B: GpuBackend> EventOps for NativeEvents<'_, B> {
    type Event = B::RawEvent;
    fn create(&self) -> Result<Self::Event> {
        unsafe { B::event_create(&self.device.native, true) }
    }
    fn record(&self, event: Self::Event) -> Result<()> {
        unsafe { B::event_record(&self.device.native, event, self.stream) }
    }
    fn query(&self, event: Self::Event) -> Result<bool> {
        unsafe { B::event_query(&self.device.native, event) }
    }
    fn elapsed(&self, start: Self::Event, end: Self::Event) -> Result<f32> {
        unsafe { B::event_elapsed(&self.device.native, start, end) }
    }
    fn destroy(&self, event: Self::Event) -> Result<()> {
        unsafe { B::event_destroy(&self.device.native, event) }
    }
}

pub(crate) fn close_stream<B: GpuBackend>(
    state: &mut GpuState<B::RawEvent>,
    device: &Device<B>,
    stream: B::RawStream,
    done: &Result<()>,
) -> bool {
    let retained = state.close(&NativeEvents { device, stream }, done);
    #[cfg(clumsy_gpu_activity)]
    if done.is_ok() && !state.slots.is_empty() {
        super::activity::collector(B::BACKEND).flush();
    }
    retained
}

#[cfg(test)]
mod tests;
