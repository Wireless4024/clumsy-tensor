use super::*;
use crate::profiling::transfer::TransferWait;
use fastrace::{
    Span,
    collector::{
        Config,
        SpanContext,
        TestReporter,
    },
};

#[test]
fn transfer_wait_reports_completion_errors_and_cancelled_cleanup_after_retain() {
    let _reporter = crate::profiling::TEST_REPORTER.lock().unwrap();
    let (reporter, records) = TestReporter::new();
    fastrace::set_reporter(reporter, Config::default());
    let root = Span::root("owned transfer outcomes", SpanContext::random());
    let Some(root_context) = SpanContext::from_span(&root) else {
        return;
    };
    let parent = root.set_local_parent();

    let ready = Rc::new(Probe::default());
    let mut initial = State::new(TestFence(ready.clone()), (), CompletionMode::Cooperative);
    initial.trace = TransferWait::new("TEST", 3, "h2d", 11);
    let mut retained = initial.retain(Owned(ready.clone()));
    assert!(retained.trace.is_some());
    assert_eq!(ready.drains.get(), 0);
    fastrace::flush();
    assert!(
        !records.lock().iter().any(|span| span.name == "gpu.transfer.wait"),
        "retain must move the live span without reporting it"
    );
    ready.ready.set(true);
    let value = match retained.poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(Ok(value)) => value,
        _ => panic!("ready traced completion"),
    };
    assert!(retained.trace.is_none());
    drop(value);
    drop(retained);
    assert_eq!(ready.drains.get(), 0);
    assert_eq!(ready.released.get(), 1);

    let cancelled = Rc::new(Probe::default());
    let mut state = State::new(
        TestFence(cancelled.clone()),
        Owned(cancelled.clone()),
        CompletionMode::Cooperative,
    );
    state.trace = TransferWait::new("TEST", 3, "d2h", 12);
    drop(state);
    assert_eq!(cancelled.drains.get(), 1);
    assert_eq!(cancelled.released.get(), 1);

    let failed = Rc::new(Probe::default());
    failed.fail.set(true);
    let mut state = State::new(
        TestFence(failed.clone()),
        Owned(failed.clone()),
        CompletionMode::Cooperative,
    );
    state.trace = TransferWait::new("TEST", 3, "h2d", 13);
    assert!(matches!(
        state.poll(&mut Context::from_waker(Waker::noop())),
        Poll::Ready(Err(_))
    ));
    assert!(
        state.trace.is_some(),
        "error span must retain the later cleanup outcome"
    );
    failed.fail.set(false);
    drop(state);
    assert_eq!(failed.drains.get(), 1);
    assert_eq!(failed.released.get(), 1);

    let cancelled_failed = Rc::new(Probe::default());
    cancelled_failed.fail.set(true);
    let mut state = State::new(
        TestFence(cancelled_failed.clone()),
        Owned(cancelled_failed.clone()),
        CompletionMode::Cooperative,
    );
    state.trace = TransferWait::new("TEST", 3, "d2h", 14);
    drop(state);
    assert_eq!(cancelled_failed.drains.get(), 1);
    assert_eq!(cancelled_failed.released.get(), 0);
    assert_eq!(cancelled_failed.recorded.get(), 1);

    let completed = Rc::new(Probe::default());
    completed.ready.set(true);
    let mut state = State::<TestFence, _>::completed(Owned(completed.clone()));
    state.trace = TransferWait::new("TEST", 3, "h2d", 15);
    drop(state);
    assert_eq!(completed.drains.get(), 0);
    assert_eq!(completed.released.get(), 1);

    let retained_error = Rc::new(Probe::default());
    retained_error.fail.set(true);
    let mut state = State::new(
        TestFence(retained_error.clone()),
        Owned(retained_error.clone()),
        CompletionMode::Cooperative,
    );
    state.trace = TransferWait::new("TEST", 3, "h2d", 16);
    assert!(matches!(
        state.poll(&mut Context::from_waker(Waker::noop())),
        Poll::Ready(Err(_))
    ));
    drop(state);
    assert_eq!(retained_error.drains.get(), 1);
    assert_eq!(retained_error.released.get(), 0);
    assert_eq!(retained_error.recorded.get(), 1);

    drop(parent);
    drop(root);
    fastrace::flush();
    let records = records.lock();
    let spans: std::vec::Vec<_> = records
        .iter()
        .filter(|span| span.name == "gpu.transfer.wait" && span.trace_id == root_context.trace_id)
        .collect();
    assert_eq!(spans.len(), 6);
    for span in spans {
        assert_eq!(span.parent_id, root_context.span_id);
        let value = |key: &str| {
            span.properties
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value.as_ref())
        };
        assert_eq!(value("io.backend"), Some("TEST"));
        assert_eq!(value("io.device"), Some("3"));
        assert_eq!(value("io.scope"), Some("caller_wait"));
        let bytes = value("io.requested_bytes").unwrap();
        let (status, cleanup) = match bytes {
            "11" | "15" => ("completed", "none"),
            "12" => ("cancelled", "drained"),
            "13" => ("error", "drained"),
            "14" => ("cancelled", "retained"),
            "16" => ("error", "retained"),
            other => panic!("unexpected request bytes {other}"),
        };
        assert_eq!(value("io.status"), Some(status));
        assert_eq!(value("io.cleanup"), Some(cleanup));
        assert_eq!(
            value("io.completed_bytes"),
            if status == "completed" { Some(bytes) } else { None }
        );
        assert_eq!(value("io.error").is_some(), status == "error");
        assert_eq!(value("io.cleanup_error").is_some(), cleanup == "retained");
        assert_eq!(
            value("gpu.elapsed_ns"),
            None,
            "host waits are independent of device event timing"
        );
    }
}
