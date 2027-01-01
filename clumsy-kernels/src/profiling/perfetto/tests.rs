use super::{
    Process,
    Recording,
    capture,
    timeline::{
        Action,
        Lane,
        Timeline,
    },
};
use crate::profiling::TraceProbe;
use clumsy_gpu_driver::profiling::record;
use fastrace::collector::{
    EventRecord,
    Reporter,
    SpanContext,
    SpanId,
    SpanRecord,
    TraceId,
};
use std::{
    fs,
    path::Path,
    time::{
        SystemTime,
        UNIX_EPOCH,
    },
};

fn span(id: u64, parent: u64, name: &'static str, start: u64, end: u64) -> SpanRecord {
    SpanRecord {
        name: name.into(),
        trace_id: TraceId(42),
        span_id: SpanId(id),
        parent_id: SpanId(parent),
        begin_time_unix_ns: start,
        duration_ns: end - start,
        ..SpanRecord::default()
    }
}

#[test]
fn final_batch_reaches_memory_file_and_json_even_without_summary_capacity() {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../target/perfetto-{stamp}"));
    fs::create_dir_all(&dir).unwrap();
    // Use the live process label for this file so the tracks, too, compare byte-for-byte.
    let json = dir.join("local");
    let trace = dir.join("test.pftrace");
    let probe = TraceProbe::new(0).with_json_file(&json).unwrap();
    let (sink, capture) = capture();
    let mut reporter = probe.reporter(sink);
    reporter.report(vec![span(2, 1, "work", 10, 20)]);
    let mut root = span(1, 0, "final root", 1, 30);
    root.links.push(SpanContext::new(TraceId(7), SpanId(5)));
    root.events.push(EventRecord {
        name: "checkpoint".into(),
        timestamp_unix_ns: 22,
        properties: vec![("a.b".into(), "first".into()), ("a_b".into(), "second".into())],
    });
    reporter.report(vec![root]);
    let recording = capture.finish();
    let mut bytes = Vec::new();
    recording.write_to(&mut bytes).unwrap();
    recording.write_file(&trace).unwrap();
    assert_eq!(
        recording.write_file(&trace).unwrap_err().kind(),
        std::io::ErrorKind::AlreadyExists
    );
    assert_eq!(bytes, fs::read(&trace).unwrap());
    let mut converted = Vec::new();
    Recording::read(&json).unwrap().write_to(&mut converted).unwrap();
    assert_eq!(bytes, converted);
    for name in ["work", "final root", "checkpoint", "property_1: a_b", "link_0"] {
        assert!(
            bytes.windows(name.len()).any(|v| v == name.as_bytes()),
            "missing {name}"
        );
    }
    drop(reporter);
    drop(probe);

    // A gang member can stop mid-character after writing complete spans.
    let mut interrupted = fs::read(&json).unwrap();
    interrupted.extend_from_slice(b"{\"name\":\"\xc3");
    fs::write(dir.join("member.jsonl"), interrupted).unwrap();
    let err = Recording::read(&dir).err().unwrap();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    assert!(err.to_string().contains("member.jsonl:3:"), "{err}");
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn only_true_contained_children_nest_even_when_the_parent_arrives_last() {
    let local = Process::new(
        "a",
        vec![
            span(3, 2, "same endpoints", 10, 60),
            span(2, 1, "nested", 10, 60),
            span(4, 1, "crossing", 40, 70),
            span(5, 1, "next", 60, 80),
            span(6, 99, "orphan", 62, 63),
            span(1, 0, "root", 10, 80),
        ],
    );
    let remote = Process::new("b", vec![span(7, 1, "peer", 15, 20), span(8, 1, "skew", 1, 5)]);
    let sources = [local, remote];
    let timeline = Timeline::build(&sources).unwrap();
    let mut stacks = vec![Vec::new(); timeline.tracks.len()];
    let mut parents = Vec::new();
    for point in &timeline.points {
        let stack = &mut stacks[point.track as usize - 1];
        match point.action {
            Action::Start(i) => {
                let id = timeline.slices[i].span.span_id.0;
                parents.push((id, stack.last().copied()));
                stack.push(id);
            }
            Action::End => {
                stack.pop().unwrap();
            }
            _ => unreachable!(),
        }
    }
    assert!(stacks.iter().all(Vec::is_empty));
    assert_eq!(
        parents,
        [
            (8, None),
            (1, None),
            (2, Some(1)),
            (3, Some(2)),
            (7, None),
            (4, None),
            (5, Some(1)),
            (6, None)
        ]
    );
    let slice = |id| timeline.slices.iter().find(|s| s.span.span_id.0 == id).unwrap();
    assert_eq!(slice(1).outgoing, [slice(7).incoming[0], slice(4).incoming[0]]);
    assert!(slice(8).incoming.is_empty());
}

#[test]
fn only_mapped_device_intervals_move_off_the_host_clock() {
    let mut completion = span(1, 0, record::COMPLETION, 1, 80);
    completion.properties.push((record::ELAPSED_NS.into(), "3".into()));
    let mut activity = span(2, 1, record::ACTIVITY, 100, 101);
    activity.properties = vec![
        (record::BACKEND.into(), "CUDA".into()),
        (record::DEVICE.into(), "2".into()),
        (record::STREAM.into(), "9".into()),
        (record::START_UNIX_NS.into(), "25".into()),
        (record::END_UNIX_NS.into(), "28".into()),
    ];
    let mut sample = span(3, 0, record::COUNTER, 120, 121);
    sample.properties = vec![
        (record::START_UNIX_NS.into(), "20".into()),
        (record::END_UNIX_NS.into(), "30".into()),
        (record::ACTIVE_PCT.into(), "12.5".into()),
    ];
    let sources = [Process::new("member", vec![completion, activity, sample])];
    let t = Timeline::build(&sources).unwrap();
    let host = &t.slices[0];
    assert!(matches!(host.lane, Lane::Host));
    assert_eq!((host.start, host.end), (1, 80));
    let device = &t.slices[1];
    assert!(matches!(device.lane, Lane::Activity("CUDA", "2", "9")));
    assert_eq!((device.start, device.end), (25, 28));
    assert_eq!(host.outgoing.len(), 1);
    assert_eq!(host.outgoing, device.incoming);
    assert!(
        t.points
            .iter()
            .any(|p| p.time == 20 && matches!(p.action, Action::Counter(12.5)))
    );
}
