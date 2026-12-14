use super::*;
use std::{
    future::Future,
    pin::Pin,
    task::{
        Context,
        Poll,
        Waker,
    },
};

#[derive(Default)]
struct TestEvent {
    recorded: bool,
    ready: bool,
    destroyed: bool,
}
#[derive(Default)]
struct Events {
    events: RefCell<Vec<TestEvent>>,
    creates: Cell<usize>,
    records: Cell<usize>,
    queries: Cell<usize>,
    elapsed: Cell<usize>,
    destroys: Cell<usize>,
    fail_create: Cell<Option<usize>>,
    fail_record: Cell<bool>,
    fail_query: Cell<bool>,
    fail_elapsed: Cell<bool>,
    fail_destroy: Cell<bool>,
}
impl Events {
    fn complete(&self) {
        for event in self.events.borrow_mut().iter_mut() {
            if event.recorded {
                event.ready = true;
            }
        }
    }
}
impl EventOps for Events {
    type Event = usize;
    fn create(&self) -> Result<usize> {
        let call = self.creates.get() + 1;
        self.creates.set(call);
        if self.fail_create.get() == Some(call) {
            return Err(Error::Invalid("test allocation failed"));
        }
        let mut events = self.events.borrow_mut();
        events.push(TestEvent::default());
        Ok(events.len() - 1)
    }
    fn record(&self, event: usize) -> Result<()> {
        self.records.set(self.records.get() + 1);
        if self.fail_record.get() {
            return Err(Error::Invalid("test recording failed"));
        }
        let mut events = self.events.borrow_mut();
        let event = &mut events[event];
        assert!(!event.destroyed);
        assert!(
            !event.recorded || event.ready,
            "a pending event must never be rerecorded"
        );
        event.recorded = true;
        event.ready = false;
        Ok(())
    }
    fn query(&self, event: usize) -> Result<bool> {
        self.queries.set(self.queries.get() + 1);
        if self.fail_query.get() {
            return Err(Error::Invalid("test query failed"));
        }
        let events = self.events.borrow();
        assert!(events[event].recorded && !events[event].destroyed);
        Ok(events[event].ready)
    }
    fn elapsed(&self, start: usize, end: usize) -> Result<f32> {
        self.elapsed.set(self.elapsed.get() + 1);
        if self.fail_elapsed.get() {
            return Err(Error::Invalid("test elapsed failed"));
        }
        let events = self.events.borrow();
        assert!(events[start].ready && events[end].ready);
        Ok(1.25)
    }
    fn destroy(&self, event: usize) -> Result<()> {
        self.destroys.set(self.destroys.get() + 1);
        if self.fail_destroy.get() {
            return Err(Error::Invalid("test destruction failed"));
        }
        let mut events = self.events.borrow_mut();
        let event = &mut events[event];
        assert!(!event.destroyed);
        assert!(!event.recorded || event.ready);
        event.destroyed = true;
        Ok(())
    }
}

fn state() -> GpuState<usize> {
    GpuState::new("test", 3, next_id())
}
fn counts() -> GpuTraceStats {
    COUNTERS.with(Cell::get)
}

#[test]
fn pending_pairs_are_not_reused_or_elapsed_and_ready_pairs_recycle() {
    let io = Events::default();
    let mut state = state();
    let first = state.start(&io, "kernel", "test.kernel").unwrap();
    state.end(&io, first);
    state.reap(&io);
    state.reap(&io);
    assert_eq!(state.pending.len(), 1);
    assert!(state.free.is_empty());
    assert_eq!(
        (io.creates.get(), io.records.get(), io.queries.get(), io.elapsed.get()),
        (2, 2, 4, 0)
    );
    io.complete();
    state.reap(&io);
    assert!(state.pending.is_empty());
    assert_eq!(io.elapsed.get(), 1);
    let second = state.start(&io, "kernel", "test.kernel").unwrap();
    assert_eq!(second, first);
    assert_eq!(
        io.creates.get(),
        2,
        "ready pairs should be reused rather than allocated per launch"
    );
    state.end(&io, second);
    io.complete();
    assert!(!state.close(&io, &Ok(())));
    assert_eq!(io.destroys.get(), 2);
}

#[test]
fn saturation_drops_telemetry_and_probe_checks_only_the_pending_head() {
    let before = counts();
    let io = Events::default();
    let mut state = state();
    for _ in 0..PAIR_LIMIT {
        let index = state.start(&io, "kernel", "test.saturated").unwrap();
        state.end(&io, index);
    }
    state.reap(&io);
    assert_eq!(
        io.queries.get(),
        2,
        "pending work must not cause a full-pool polling scan"
    );
    assert!(state.start(&io, "kernel", "test.skipped").is_none());
    assert_eq!(io.creates.get(), PAIR_LIMIT * 2);
    assert_eq!(state.pending.len(), PAIR_LIMIT);
    assert_eq!(counts().dropped, before.dropped + 1);
    io.complete();
    state.reap(&io);
    assert_eq!(io.elapsed.get(), PAIR_LIMIT);
    assert_eq!(counts().completed, before.completed + PAIR_LIMIT as u64);
    let recycled = state.start(&io, "kernel", "test.recycled").unwrap();
    assert_eq!(io.creates.get(), PAIR_LIMIT * 2);
    state.end(&io, recycled);
    io.complete();
    state.close(&io, &Ok(()));
    assert_eq!(io.destroys.get(), PAIR_LIMIT * 2);
}

#[test]
fn partial_allocation_and_failed_recording_retain_handles_until_teardown() {
    for partial in [true, false] {
        let io = Events::default();
        let mut state = state();
        if partial {
            io.fail_create.set(Some(2));
        } else {
            io.fail_record.set(true);
        }
        assert!(state.start(&io, "kernel", "test.failed.start").is_none());
        assert_eq!(state.slots[0].phase, Phase::Retired);
        assert!(state.slots[0].sample.is_none());
        assert_eq!(io.destroys.get(), 0);
        assert!(state.pending.is_empty());
        state.close(&io, &Ok(()));
        assert_eq!(io.destroys.get(), if partial { 1 } else { 2 });
    }
}

#[test]
fn failed_queries_or_elapsed_retire_pairs_and_uncertain_cleanup_keeps_handles() {
    for query in [true, false] {
        let io = Events::default();
        let mut state = state();
        let index = state.start(&io, "kernel", "test.failed.query").unwrap();
        state.end(&io, index);
        io.complete();
        io.fail_query.set(query);
        io.fail_elapsed.set(!query);
        state.reap(&io);
        assert!(state.pending.is_empty() && state.free.is_empty());
        assert_eq!(state.slots[index].phase, Phase::Retired);
        assert_eq!(io.destroys.get(), 0);
        assert!(!state.close(&io, &Err(Error::Invalid("test stream sync failed"))));
        assert_eq!(
            io.destroys.get(),
            0,
            "failed stream completion must retain native handles"
        );
        assert!(state.slots[index].events.iter().all(Option::is_some));
    }
    let io = Events::default();
    let mut state = state();
    state.start(&io, "kernel", "test.forgotten.guard").unwrap();
    io.complete();
    io.fail_destroy.set(true);
    assert!(
        state.close(&io, &Ok(())),
        "failed destroy must request retention of the stream's device owner"
    );
    assert_eq!(io.destroys.get(), 2);
    assert!(state.slots[0].sample.is_none());
}

#[test]
fn rejected_submission_waits_for_ready_events_then_recycles_without_a_duration() {
    let before = counts();
    let io = Events::default();
    let mut state = state();
    let index = state.start(&io, "kernel", "test.rejected").unwrap();
    state.slots[index].sample.as_mut().unwrap().failed = true;
    state.end(&io, index);
    state.reap(&io);
    assert_eq!(state.pending.len(), 1);
    assert!(state.free.is_empty());
    io.complete();
    state.reap(&io);
    assert!(state.pending.is_empty());
    assert_eq!(state.free, [index]);
    assert_eq!(
        io.elapsed.get(),
        0,
        "a rejected operation has no GPU execution duration"
    );
    assert_eq!(counts().errors, before.errors + 1);
    assert_eq!(counts().completed, before.completed);
    state.close(&io, &Ok(()));
}

#[test]
fn invalid_native_durations_are_errors_while_zero_is_a_valid_measurement() {
    assert_eq!(elapsed_ns(1.25).unwrap(), 1_250_000);
    assert_eq!(elapsed_ns(0.0).unwrap(), 0);
    for ms in [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
        assert!(elapsed_ns(ms).is_err());
    }
}

#[test]
fn absent_or_unsampled_parent_and_nested_suppression_disable_native_entry() {
    assert!(!enabled());
    let root = TraceSpan::root("unsampled", SpanContext::random().sampled(false));
    let parent = root.set_local_parent();
    assert!(!enabled());
    drop(parent);
    drop(root);
    let root = TraceSpan::root("sampling gate", SpanContext::random());
    let _parent = root.set_local_parent();
    let sampled = SpanContext::from_span(&root).is_some();
    assert_eq!(enabled(), sampled);
    let first = suppress_gpu();
    let second = suppress_gpu();
    assert!(!enabled());
    drop(first);
    assert!(!enabled());
    drop(second);
    assert_eq!(enabled(), sampled);
}

struct PendingProbe {
    pending: Cell<usize>,
    calls: Cell<usize>,
}
impl Probe for PendingProbe {
    fn probe(&self) -> usize {
        self.calls.set(self.calls.get() + 1);
        self.pending.get()
    }
}
fn registered_probe() -> Rc<PendingProbe> {
    let probe = Rc::new(PendingProbe {
        pending: Cell::new(1),
        calls: Cell::new(0),
    });
    let erased: Rc<dyn Probe> = probe.clone();
    STREAMS.with(|streams| streams.borrow_mut().push(Rc::downgrade(&erased)));
    probe
}

#[test]
fn weak_registry_does_not_own_resources_and_cancelled_drain_preserves_pending_work() {
    let probe = registered_probe();
    assert_eq!(Rc::strong_count(&probe), 1);
    assert_eq!(probe_gpu().pending, 1);
    let mut future = std::boxed::Box::pin(drain_gpu());
    let mut cx = Context::from_waker(Waker::noop());
    assert!(future.as_mut().poll(&mut cx).is_pending());
    drop(future);
    assert_eq!(probe_gpu().pending, 1);
    assert_eq!(Rc::strong_count(&probe), 1);
    let mut future = std::boxed::Box::pin(drain_gpu());
    assert!(future.as_mut().poll(&mut cx).is_pending());
    probe.pending.set(0);
    assert!(matches!(
        Pin::new(&mut future).poll(&mut cx),
        Poll::Ready(GpuTraceStats { pending: 0, .. })
    ));
    drop(future);
    let weak = Rc::downgrade(&probe);
    drop(probe);
    assert!(weak.upgrade().is_none());
    assert_eq!(probe_gpu().pending, 0);
    assert!(STREAMS.with(|streams| streams.borrow().is_empty()));
}

#[test]
fn late_gpu_span_keeps_its_identity_duration_and_error_properties() {
    use fastrace::collector::{
        Config,
        TestReporter,
    };
    let _reporter = crate::profiling::TEST_REPORTER.lock().unwrap();
    let (reporter, records) = TestReporter::new();
    fastrace::set_reporter(reporter, Config::default());
    let root = TraceSpan::root("GPU late root", SpanContext::random());
    // This crate deliberately does not enable global collection. The enabled
    // feature lane runs this record-level proof; the no-enable lane stays inert.
    let Some(root_context) = SpanContext::from_span(&root) else {
        return;
    };
    let parent = root.set_local_parent();
    let io = Events::default();
    let mut state = state();
    let success = state.start(&io, "kernel", "test.late.success").unwrap();
    state.end(&io, success);
    let failure = state
        .start_with_transfer(
            &io,
            "transfer",
            "copy.h2d",
            Some(Transfer {
                direction: "h2d",
                bytes: 64,
            }),
        )
        .unwrap();
    state.slots[failure].sample.as_mut().unwrap().failed = true;
    state.end(&io, failure);
    drop(parent);
    drop(root);
    fastrace::flush();
    assert!(records.lock().iter().any(|span| span.name == "GPU late root"));
    assert!(!records.lock().iter().any(|span| span.name == "gpu.completion"));
    io.complete();
    state.reap(&io);
    fastrace::flush();
    let records = records.lock();
    let spans: Vec<_> = records
        .iter()
        .filter(|span| span.trace_id == root_context.trace_id && span.name == "gpu.completion")
        .collect();
    assert_eq!(spans.len(), 2);
    for span in &spans {
        assert_eq!(span.parent_id, root_context.span_id);
        let value = |key: &str| {
            span.properties
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value.as_ref())
        };
        assert_eq!(value("gpu.backend"), Some("test"));
        assert_eq!(value("gpu.device"), Some("3"));
        assert!(value("gpu.owner").unwrap().parse::<u64>().unwrap() > 0);
        assert!(value("gpu.stream").unwrap().parse::<u64>().unwrap() > 0);
        match value("gpu.operation") {
            Some("test.late.success") => {
                assert_eq!(value("gpu.kind"), Some("kernel"));
                assert_eq!(value("gpu.status"), Some("completed"));
                assert_eq!(value("gpu.elapsed_ns"), Some("1250000"));
                assert_eq!(value("gpu.error"), None);
            }
            Some("copy.h2d") => {
                assert_eq!(value("gpu.kind"), Some("transfer"));
                assert_eq!(value("gpu.direction"), Some("h2d"));
                assert_eq!(value("gpu.bytes"), Some("64"));
                assert_eq!(value("gpu.status"), Some("error"));
                assert_eq!(value("gpu.elapsed_ns"), None);
                assert_eq!(value("gpu.error"), Some("GPU operation submission failed"));
            }
            other => panic!("unexpected GPU operation {other:?}"),
        }
    }
    assert!(
        !records
            .iter()
            .any(|span| span.name.is_empty() && span.trace_id == root_context.trace_id),
        "properties must remain on the completed span itself"
    );
    drop(records);
    state.close(&io, &Ok(()));
}
