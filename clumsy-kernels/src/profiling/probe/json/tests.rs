use std::{
    ffi::OsString,
    fs,
    path::Path,
    sync::{
        Arc,
        Mutex,
        Weak,
        atomic::{
            AtomicBool,
            AtomicU64,
            AtomicUsize,
            Ordering,
        },
    },
    time::{
        SystemTime,
        UNIX_EPOCH,
    },
    vec,
    vec::Vec,
};

use fastrace::collector::{
    Reporter,
    SpanId as FastraceSpanId,
    TraceId as FastraceTraceId,
};
use serde_json::{
    Value,
    json,
};

use super::super::{
    ProbeState,
    TraceProbe,
};
use super::*;

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../target")
            .join(std::format!(
                "trace-probe-json-{}-{stamp}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed),
            ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn host(name: &'static str) -> SpanRecord {
    SpanRecord {
        name: name.into(),
        duration_ns: 42,
        ..SpanRecord::default()
    }
}

fn read_lines(path: &Path) -> Vec<Value> {
    let contents = fs::read_to_string(path).unwrap();
    assert!(contents.ends_with('\n'));
    contents
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[test]
fn attachment_failure_preserves_inline_values_and_forwarded_records() {
    let directory = Directory::new();
    for exists in [false, true] {
        let path = directory.0.join(if exists { "busy.jsonl" } else { "new.jsonl" });
        let attachment = path.with_extension("jsonl.gpu");
        if exists {
            fs::write(&attachment, b"already here").unwrap();
        }
        let probe = TraceProbe::new(0).with_json_file(&path).unwrap();
        let (inner, forwarded) = fastrace::collector::TestReporter::new();
        let mut reporter = probe.reporter(inner);
        let mut span = host("gpu.activity");
        span.properties = [
            ("gpu.provider", "cupti"),
            ("gpu.device", "0"),
            ("gpu.kind", "transfer"),
            ("gpu.start_ns", "2"),
            ("gpu.end_ns", "5"),
            ("gpu.submission", "9"),
            ("gpu.correlation", "17"),
            ("cupti.device", "0"),
            ("cupti.context", "27"),
            ("cupti.stream", "33"),
            ("gpu.bytes", "8192"),
        ]
        .map(|(k, v)| (k.into(), v.into()))
        .into();
        reporter.report(vec![span]);
        let records = forwarded.lock();
        assert_eq!(records[0].properties.len(), 11);
        let lines = read_lines(&path);
        assert_eq!(lines[0]["properties"][10], json!(["gpu.bytes", "8192"]));
        let link = if exists { "unavailable" } else { "v1:16:112" };
        assert_eq!(lines[0]["properties"][11], json!(["gpu.detail", link]));
        let data = fs::read(attachment).unwrap();
        if exists {
            assert_eq!(data, b"already here");
        } else {
            assert_eq!(&data[120..], &8192u64.to_le_bytes());
        }
    }
}

#[test]
fn json_lines_preserve_all_raw_fields_and_flush_every_batch_without_group_capacity() {
    let directory = Directory::new();
    let path = directory.0.join("raw.jsonl");
    let mut probe = TraceProbe::new(0).with_json_file(&path).unwrap();
    let record = SpanRecord {
        trace_id: FastraceTraceId(0x12ab),
        span_id: FastraceSpanId(0x34cd),
        parent_id: FastraceSpanId(0x45ef),
        begin_time_unix_ns: 1_700_000_000_000_000_123,
        duration_ns: 42,
        name: "read \"weights\"\\cache\n雪".into(),
        properties: vec![
            ("duplicate".into(), "first".into()),
            ("duplicate".into(), "second".into()),
            ("escaped".into(), "quote \" slash \\ newline \n nul \0".into()),
            ("unicode".into(), "gpu σ 雪".into()),
        ],
        events: vec![
            EventRecord {
                name: "event\nα".into(),
                timestamp_unix_ns: 1_700_000_000_000_000_124,
                properties: vec![("same".into(), "a".into()), ("same".into(), "b\t雪".into())],
            },
            EventRecord {
                name: "event\nα".into(),
                timestamp_unix_ns: 1_700_000_000_000_000_125,
                properties: vec![],
            },
        ],
        links: vec![
            SpanContext {
                trace_id: FastraceTraceId(0x123456789abcdef0123456789abcdef0),
                span_id: FastraceSpanId(u64::MAX),
                sampled: true,
            },
            SpanContext {
                trace_id: FastraceTraceId(0),
                span_id: FastraceSpanId(1),
                sampled: false,
            },
        ],
    };
    probe.report(vec![record]);
    assert_eq!(
        read_lines(&path),
        vec![json!({
            "trace_id": "000000000000000000000000000012ab",
            "span_id": "00000000000034cd",
            "parent_id": "00000000000045ef",
            "begin_time_unix_ns": 1_700_000_000_000_000_123u64,
            "duration_ns": 42,
            "name": "read \"weights\"\\cache\n雪",
            "properties": [
                ["duplicate", "first"],
                ["duplicate", "second"],
                ["escaped", "quote \" slash \\ newline \n nul \0"],
                ["unicode", "gpu σ 雪"],
            ],
            "events": [
                {
                    "name": "event\nα",
                    "timestamp_unix_ns": 1_700_000_000_000_000_124u64,
                    "properties": [["same", "a"], ["same", "b\t雪"]],
                },
                {
                    "name": "event\nα",
                    "timestamp_unix_ns": 1_700_000_000_000_000_125u64,
                    "properties": [],
                },
            ],
            "links": [
                {
                    "trace_id": "123456789abcdef0123456789abcdef0",
                    "span_id": "ffffffffffffffff",
                    "sampled": true,
                },
                {
                    "trace_id": "00000000000000000000000000000000",
                    "span_id": "0000000000000001",
                    "sampled": false,
                },
            ],
        })]
    );

    // A label rejected by the aggregate key bound still reaches the raw file.
    let long_name = "雪".repeat(120);
    let mut oversized = host("placeholder");
    oversized.name = long_name.clone().into();
    probe.report(vec![oversized, host("later batch")]);
    probe.report(vec![]);
    let lines = read_lines(&path);
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[1]["name"], long_name);
    assert_eq!(lines[2]["name"], "later batch");
    assert!(lines[2]["properties"].as_array().unwrap().is_empty());
    assert!(lines[2]["events"].as_array().unwrap().is_empty());
    assert!(lines[2]["links"].as_array().unwrap().is_empty());
    let snapshot = probe.snapshot();
    assert!(snapshot.host.is_empty());
    assert!(snapshot.gpu.is_empty());
    assert_eq!(snapshot.stats.records, 3);
    assert_eq!(snapshot.stats.host_dropped, 3);
    assert!(probe.file_enabled());
    assert_eq!(
        probe.clone().file_status(),
        Some(TraceFileStatus {
            path,
            records_written: 3,
            records_affected: 0,
            records_skipped: 0,
            error: None,
        })
    );
}

#[test]
fn env_configuration_is_optional_and_fresh_paths_never_replace_files() {
    let plain = TraceProbe::new(1).with_env_value(None).unwrap();
    assert!(!plain.file_enabled());
    assert_eq!(plain.file_status(), None);
    let empty = TraceProbe::new(1).with_env_value(Some(OsString::new())).unwrap_err();
    assert_eq!(empty.kind(), io::ErrorKind::InvalidInput);
    assert!(empty.to_string().contains("CLUMSY_TRACE_FILE"));
    assert_eq!(
        TraceProbe::new(1).with_json_file(Path::new("")).unwrap_err().kind(),
        io::ErrorKind::InvalidInput,
    );

    let directory = Directory::new();
    let existing = directory.0.join("existing.jsonl");
    fs::write(&existing, b"keep this file").unwrap();
    let error = TraceProbe::new(1).with_json_file(&existing).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(fs::read(&existing).unwrap(), b"keep this file");

    let path = directory.0.join("fresh.jsonl");
    let configured = TraceProbe::new(1)
        .with_env_value(Some(path.clone().into_os_string()))
        .unwrap();
    assert!(configured.file_enabled());
    assert_eq!(configured.file_status().unwrap().path, path);
    let unused = directory.0.join("unused.jsonl");
    let error = configured.clone().with_json_file(&unused).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
    assert!(!unused.exists());
    assert!(configured.file_enabled());
}

#[derive(Default)]
struct WriterState {
    bytes: Vec<u8>,
    writes: usize,
    flushes: usize,
    remaining: Option<usize>,
    fail_flush: bool,
}

struct ControlledWriter(Arc<Mutex<WriterState>>);
impl Write for ControlledWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let mut state = self.0.lock().unwrap();
        state.writes += 1;
        let count = match state.remaining {
            Some(0) => return Err(io::Error::other("injected write failure")),
            Some(remaining) => bytes.len().min(remaining),
            None => bytes.len(),
        };
        state.bytes.extend_from_slice(&bytes[..count]);
        if let Some(remaining) = &mut state.remaining {
            *remaining -= count;
        }
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        let mut state = self.0.lock().unwrap();
        state.flushes += 1;
        if state.fail_flush {
            Err(io::Error::other("injected flush failure"))
        } else {
            Ok(())
        }
    }
}

fn with_writer(probe: TraceProbe, writer: impl Write + Send + 'static) -> TraceProbe {
    *probe.file.lock().unwrap() = Some(JsonFile::new(PathBuf::from("injected.jsonl"), writer));
    probe
}

struct CountReporter(Arc<AtomicUsize>);
impl Reporter for CountReporter {
    fn report(&mut self, spans: Vec<SpanRecord>) {
        self.0.fetch_add(spans.len(), Ordering::Relaxed);
    }
}

#[test]
fn first_write_error_disables_output_without_drop_retries_and_preserves_other_reporting() {
    let writer = Arc::new(Mutex::new(WriterState::default()));
    let probe = with_writer(TraceProbe::new(4), ControlledWriter(writer.clone()));
    let forwarded = Arc::new(AtomicUsize::new(0));
    let mut reporter = probe.reporter(CountReporter(forwarded.clone()));
    reporter.report(vec![host("kept")]);
    assert_eq!(probe.file_status().unwrap().records_written, 1);

    writer.lock().unwrap().remaining = Some(8);
    reporter.report(vec![host("kept"), host("second")]);
    let status = probe.file_status().unwrap();
    assert!(!probe.file_enabled());
    assert_eq!(status.records_written, 1);
    assert_eq!(status.records_affected, 2);
    assert_eq!(status.records_skipped, 0);
    assert!(status.error.as_deref().unwrap().contains("injected write failure"));
    let calls_after_error = {
        let state = writer.lock().unwrap();
        (state.writes, state.flushes, state.bytes.len())
    };
    reporter.report(vec![host("kept")]);
    assert_eq!(probe.file_status().unwrap().records_skipped, 1);
    assert_eq!(probe.file_status().unwrap().error, status.error);
    assert_eq!(probe.snapshot().stats.records, 4);
    assert_eq!(probe.snapshot().stats.host_samples, 4);
    assert_eq!(forwarded.load(Ordering::Relaxed), 4);
    drop(reporter);
    drop(probe);
    let state = writer.lock().unwrap();
    assert_eq!((state.writes, state.flushes, state.bytes.len()), calls_after_error);
}

#[test]
fn flush_errors_mark_the_entire_batch_affected_and_skip_later_records() {
    let writer = Arc::new(Mutex::new(WriterState {
        fail_flush: true,
        ..WriterState::default()
    }));
    let mut probe = with_writer(TraceProbe::new(2), ControlledWriter(writer.clone()));
    probe.report(vec![host("a"), host("b")]);
    let status = probe.file_status().unwrap();
    assert_eq!(status.records_written, 0);
    assert_eq!(status.records_affected, 2);
    assert!(status.error.as_deref().unwrap().contains("injected flush failure"));
    let calls_after_error = {
        let state = writer.lock().unwrap();
        assert_eq!(state.flushes, 1);
        (state.writes, state.flushes, state.bytes.len())
    };
    probe.report(vec![host("a")]);
    assert_eq!(probe.file_status().unwrap().records_skipped, 1);
    assert_eq!(probe.snapshot().stats.host_samples, 3);
    drop(probe);
    let state = writer.lock().unwrap();
    assert_eq!((state.writes, state.flushes, state.bytes.len()), calls_after_error);
}

#[test]
fn file_io_runs_after_releasing_the_aggregate_lock() {
    struct InspectWriter {
        state: Weak<Mutex<ProbeState>>,
        observed: Arc<AtomicBool>,
    }
    impl Write for InspectWriter {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            let state = self.state.upgrade().unwrap();
            let aggregate = state.try_lock().expect("file output must not hold the aggregate mutex");
            assert_eq!(aggregate.stats.records, 1);
            self.observed.store(true, Ordering::Relaxed);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let probe = TraceProbe::new(1);
    let observed = Arc::new(AtomicBool::new(false));
    let writer = InspectWriter {
        state: Arc::downgrade(&probe.state),
        observed: observed.clone(),
    };
    let mut probe = with_writer(probe, writer);
    probe.report(vec![host("observed")]);
    assert!(observed.load(Ordering::Relaxed));
}
