use std::{
    borrow::Cow,
    string::ToString,
    vec,
};

use fastrace::collector::{
    SpanId,
    TraceId,
};

use super::*;

fn host(name: &'static str, duration_ns: u64) -> SpanRecord {
    SpanRecord {
        name: name.into(),
        duration_ns,
        ..SpanRecord::default()
    }
}

fn gpu(operation: &'static str, elapsed_ns: Option<&'static str>, duration_ns: u64) -> SpanRecord {
    let mut span = host("gpu.completion", duration_ns);
    span.properties = vec![
        ("gpu.backend".into(), "cuda".into()),
        ("gpu.device".into(), "0".into()),
        ("gpu.owner".into(), "11".into()),
        ("gpu.stream".into(), "23".into()),
        ("gpu.operation".into(), operation.into()),
        ("gpu.kind".into(), "kernel".into()),
        ("gpu.status".into(), "completed".into()),
    ];
    if let Some(elapsed_ns) = elapsed_ns {
        span.properties.push(("gpu.elapsed_ns".into(), elapsed_ns.into()));
    }
    span
}

fn property(span: &mut SpanRecord, key: &'static str, value: impl Into<Cow<'static, str>>) {
    let value = value.into();
    if let Some((_, existing)) = span.properties.iter_mut().find(|(name, _)| name.as_ref() == key) {
        *existing = value;
    } else {
        span.properties.push((key.into(), value));
    }
}

#[test]
fn host_totals_remain_exact_above_u64() {
    let mut probe = TraceProbe::new(2);
    probe.report(vec![host("tensor.add", u64::MAX), host("tensor.add", u64::MAX)]);
    let snapshot = probe.snapshot();
    assert_eq!(snapshot.host.len(), 1);
    assert_eq!(snapshot.host[0].name, "tensor.add");
    assert_eq!(snapshot.host[0].count, 2);
    assert_eq!(snapshot.host[0].total_ns, u128::from(u64::MAX) * 2);
    assert_eq!(snapshot.host[0].max_ns, u64::MAX);
    assert_eq!(snapshot.stats.records, 2);
    assert_eq!(snapshot.stats.host_samples, 2);
}

#[test]
fn gpu_measurements_are_independent_of_host_lifetime() {
    let mut probe = TraceProbe::new(8);
    probe.report(vec![
        gpu("matmul", Some("700"), 9_000_000),
        gpu("matmul", Some("400"), 18_000_000),
    ]);
    let snapshot = probe.snapshot();
    assert_eq!(snapshot.host[0].total_ns, 27_000_000);
    assert_eq!(snapshot.gpu.len(), 1);
    let row = &snapshot.gpu[0];
    assert_eq!(row.backend.as_deref(), Some("cuda"));
    assert_eq!(row.device.as_deref(), Some("0"));
    assert_eq!(row.owner.as_deref(), Some("11"));
    assert_eq!(row.stream.as_deref(), Some("23"));
    assert_eq!(row.operation, "matmul");
    assert_eq!(row.kind.as_deref(), Some("kernel"));
    assert_eq!(row.count, 2);
    assert_eq!(row.total_ns, 1_100);
    assert_eq!(row.max_ns, 700);
    assert_eq!(snapshot.stats.gpu_samples, 2);
}

#[test]
fn late_children_do_not_require_a_retained_parent_or_batch() {
    let mut probe = TraceProbe::new(8);
    let mut parent = host("request", 100);
    parent.trace_id = TraceId(7);
    parent.span_id = SpanId(1);
    let mut child = gpu("matmul", Some("30"), 900);
    child.trace_id = parent.trace_id;
    child.span_id = SpanId(2);
    child.parent_id = parent.span_id;

    probe.report(vec![parent]);
    probe.report(vec![child.clone()]);
    let snapshot = probe.snapshot();
    assert_eq!(snapshot.stats.batches, 2);
    assert_eq!(snapshot.gpu[0].total_ns, 30);

    let mut child_first = TraceProbe::new(8);
    child_first.report(vec![child]);
    assert_eq!(child_first.snapshot().gpu, snapshot.gpu);
}

#[test]
fn capacity_keeps_first_groups_and_updates_existing_ones() {
    let mut probe = TraceProbe::new(2);
    probe.report(vec![host("z", 10), host("a", 20), host("overflow", 30), host("z", 40)]);
    let snapshot = probe.snapshot();
    assert_eq!(snapshot.host.len(), 2);
    assert_eq!(snapshot.host[0].name, "a");
    assert_eq!(snapshot.host[1].name, "z");
    assert_eq!(snapshot.host[1].count, 2);
    assert_eq!(snapshot.host[1].total_ns, 50);
    assert_eq!(snapshot.stats.host_samples, 3);
    assert_eq!(snapshot.stats.host_dropped, 1);
    assert_eq!(snapshot.stats.capacity_drops, 1);

    let mut gpu_probe = TraceProbe::new(2);
    gpu_probe.report(vec![
        gpu("first", Some("10"), 100),
        gpu("overflow", Some("20"), 200),
        gpu("first", Some("30"), 300),
    ]);
    let snapshot = gpu_probe.snapshot();
    assert_eq!(snapshot.host.len() + snapshot.gpu.len(), snapshot.max_groups);
    assert_eq!(snapshot.host[0].count, 3);
    assert_eq!(snapshot.gpu[0].operation, "first");
    assert_eq!(snapshot.gpu[0].total_ns, 40);
    assert_eq!(snapshot.stats.gpu_samples, 2);
    assert_eq!(snapshot.stats.gpu_dropped, 1);
    assert_eq!(snapshot.stats.capacity_drops, 1);
}

#[test]
fn absent_invalid_and_error_measurements_are_not_zero_samples() {
    let mut probe = TraceProbe::new(4);
    let mut error = gpu("matmul", None, 900);
    property(&mut error, "gpu.status", "error");
    property(&mut error, "gpu.error", "event query failed");
    let mut duplicate = gpu("matmul", Some("10"), 900);
    duplicate.properties.push(("gpu.elapsed_ns".into(), "20".into()));
    probe.report(vec![
        error,
        gpu("matmul", None, 900),
        gpu("matmul", Some("not a duration"), 900),
        gpu("matmul", Some("18446744073709551616"), 900),
        gpu("matmul", Some("-1"), 900),
        duplicate,
        gpu("matmul", Some("0"), 900),
    ]);
    let snapshot = probe.snapshot();
    assert_eq!(snapshot.stats.host_samples, 7);
    assert_eq!(snapshot.stats.gpu_errors, 1);
    assert_eq!(snapshot.stats.gpu_missing_elapsed, 1);
    assert_eq!(snapshot.stats.gpu_invalid_elapsed, 4);
    assert_eq!(snapshot.stats.gpu_samples, 1);
    assert_eq!(snapshot.gpu[0].count, 1);
    assert_eq!(snapshot.gpu[0].total_ns, 0);
}

#[test]
fn gpu_identity_distinguishes_owners_and_streams() {
    let mut probe = TraceProbe::new(8);
    let first = gpu("matmul", Some("10"), 100);
    let mut other_owner = first.clone();
    property(&mut other_owner, "gpu.owner", "12");
    let mut other_stream = first.clone();
    property(&mut other_stream, "gpu.stream", "24");
    probe.report(vec![first, other_owner, other_stream]);
    let snapshot = probe.snapshot();
    assert_eq!(snapshot.gpu.len(), 3);
    assert!(snapshot.gpu.iter().all(|row| row.count == 1));
    assert_eq!(snapshot.gpu[0].owner.as_deref(), Some("11"));
    assert_eq!(snapshot.gpu[0].stream.as_deref(), Some("23"));
    assert_eq!(snapshot.gpu[1].stream.as_deref(), Some("24"));
    assert_eq!(snapshot.gpu[2].owner.as_deref(), Some("12"));
}

#[test]
fn missing_identity_is_preserved_and_gpu_properties_do_not_reclassify_host_spans() {
    let mut probe = TraceProbe::new(8);
    let mut measured = host("custom.operation", 1_000);
    property(&mut measured, "gpu.elapsed_ns", "25");
    let mut host_only = host("kernel.enqueue", 1_000);
    property(&mut host_only, "gpu.backend", "hip");
    probe.report(vec![measured, host_only]);
    let snapshot = probe.snapshot();
    assert_eq!(snapshot.gpu.len(), 1);
    assert_eq!(snapshot.gpu[0].operation, "custom.operation");
    assert_eq!(snapshot.gpu[0].backend, None);
    assert_eq!(snapshot.gpu[0].device, None);
    assert_eq!(snapshot.stats.gpu_missing_elapsed, 0);
}

#[test]
fn empty_batches_and_zero_capacity_have_explicit_accounting() {
    let mut probe = TraceProbe::new(0);
    probe.report(vec![]);
    probe.report(vec![host("host", 1), gpu("matmul", Some("2"), 100)]);
    let snapshot = probe.snapshot();
    assert!(snapshot.host.is_empty());
    assert!(snapshot.gpu.is_empty());
    assert_eq!(snapshot.stats.batches, 2);
    assert_eq!(snapshot.stats.empty_batches, 1);
    assert_eq!(snapshot.stats.records, 2);
    assert_eq!(snapshot.stats.host_dropped, 2);
    assert_eq!(snapshot.stats.gpu_dropped, 1);
    assert_eq!(snapshot.stats.capacity_drops, 3);
}

#[test]
fn oversized_identities_are_rejected_without_truncation() {
    let mut probe = TraceProbe::new(8);
    let oversized = "x".repeat(MAX_TRACE_KEY_BYTES + 1);
    let mut host_record = host("placeholder", 10);
    host_record.name = oversized.clone().into();
    let mut gpu_record = gpu("placeholder", Some("10"), 1_000);
    property(&mut gpu_record, "gpu.operation", oversized);
    probe.report(vec![host_record, gpu_record]);
    let snapshot = probe.snapshot();
    assert_eq!(snapshot.host.len(), 1);
    assert!(snapshot.gpu.is_empty());
    assert_eq!(snapshot.stats.host_dropped, 1);
    assert_eq!(snapshot.stats.gpu_dropped, 1);
    assert_eq!(snapshot.stats.oversized_key_drops, 2);
    assert_eq!(snapshot.stats.capacity_drops, 0);
}

#[test]
fn wrapper_forwards_unchanged_records_and_releases_probe_lock() {
    struct Downstream {
        probe: TraceProbe,
        received: Arc<Mutex<Vec<SpanRecord>>>,
    }
    impl Reporter for Downstream {
        fn report(&mut self, spans: Vec<SpanRecord>) {
            // Taking a snapshot here would deadlock if forwarding retained the lock.
            assert_eq!(self.probe.snapshot().stats.records, spans.len() as u64);
            self.received.lock().unwrap().extend(spans);
        }
    }

    let probe = TraceProbe::new(4);
    let received = Arc::new(Mutex::new(Vec::new()));
    let mut reporter = probe.reporter(Downstream {
        probe: probe.clone(),
        received: received.clone(),
    });
    let mut span = gpu("matmul", Some("35"), 900);
    property(&mut span, "unrelated.attribute", 17.to_string());
    let batch = vec![span];
    reporter.report(batch.clone());
    assert_eq!(*received.lock().unwrap(), batch);
    assert_eq!(probe.snapshot().gpu[0].total_ns, 35);
}
