//! Real file operations exercise tracing without changing their local ownership.
use super::*;
use crate::fs::ReadRequest;
use fastrace::{
    Span,
    collector::{
        Config,
        Reporter,
        SpanContext,
        SpanRecord,
    },
    future::FutureExt as FastraceFutureExt,
};
use futures_util::FutureExt;
use std::sync::{
    Arc,
    Mutex,
    mpsc,
};

struct Records(Arc<Mutex<Vec<SpanRecord>>>);
impl Reporter for Records {
    fn report(&mut self, spans: Vec<SpanRecord>) {
        self.0.lock().unwrap().extend(spans);
    }
}
fn property<'a>(span: &'a SpanRecord, key: &str) -> Option<&'a str> {
    span.properties
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value.as_ref())
}

#[test]
fn file_traces_preserve_local_buffers_cancellation_and_exact_request_boundaries() {
    let records = Arc::new(Mutex::new(Vec::new()));
    fastrace::set_reporter(Records(records.clone()), Config::default());
    for backend in [crate::Backend::Auto, crate::Backend::Poll] {
        let fixture = TestFile::new();
        let path = fixture.path();
        let length = crate::blocking_io::TRANSFER_BYTES + 137;
        let expected = (0..length).map(|n| (n % 251) as u8).collect::<Vec<_>>();
        std::fs::write(&path, &expected).unwrap();
        let mut runtime = crate::Runtime::builder()
            .backend(backend)
            .blocking_workers(1)
            .blocking_capacity(2)
            .build()
            .unwrap();
        let selected = if runtime.backend() == crate::Backend::IoUring {
            "io_uring"
        } else {
            "worker"
        };
        let context = SpanContext::random();
        let root = Span::root("runtime.storage.test", context);
        let collecting = SpanContext::from_span(&root).is_some();
        runtime.block_on(
            async {
                let mut file = OpenOptions::new().read(true).write(true).open(&path).await.unwrap();
                assert_eq!(
                    file.try_clone_std().await.unwrap().metadata().unwrap().len(),
                    length as u64
                );
                assert_eq!(file.write_at(vec![expected[0]], 0).await.0.unwrap(), 1);
                file.flush().await.unwrap();
                let metadata = file.metadata().await.unwrap();
                assert_eq!(metadata.length, length as u64);
                assert!(File::open(&fixture.0.join("missing")).await.is_err());

                let owner = Rc::new(());
                let buffer = LocalBuf {
                    bytes: vec![9; length + 8],
                    owner: owner.clone(),
                    owner_thread: std::thread::current().id(),
                };
                let pointer = buffer.read_ptr();
                let completion = ReadRequest::new((), file.clone(), 0, buffer.slice(..length))
                    .checked(metadata)
                    .read()
                    .await;
                completion.result.unwrap();
                assert_eq!(completion.completed_bytes, length);
                let buffer = completion.buffer.into_inner();
                assert_eq!(buffer.read_ptr(), pointer);
                assert_eq!(&buffer.bytes[..length], &expected);
                assert_eq!(&buffer.bytes[length..], &[9; 8]);
                drop(buffer);
                assert_eq!(Rc::strong_count(&owner), 1);

                let (result, bytes) = file.read_at(vec![0; 4], 0).await;
                assert_eq!(result.unwrap(), 4);
                assert_eq!(bytes, expected[..4]);
                assert_eq!(
                    file.read_at(vec![0; 4], u64::MAX).await.0.unwrap_err().kind(),
                    io::ErrorKind::InvalidInput
                );
                let standard = File::from(StdFile::open(&path).await.unwrap());
                let (result, bytes) = standard.read_at(vec![0; 4], 0).await;
                assert_eq!(result.unwrap(), 4);
                assert_eq!(bytes, expected[..4]);

                if backend == crate::Backend::Poll {
                    // With one worker, entering the following job proves it already
                    // sent the metadata result. Keep the local runtime from collecting
                    // either result until the witness event has been recorded.
                    async {
                        let (tx, rx) = mpsc::channel();
                        let mut meta = Box::pin(file.metadata());
                        assert!(meta.as_mut().now_or_never().is_none());
                        let mut witness = Box::pin(crate::run_blocking(move || tx.send(()).unwrap()));
                        assert!(witness.as_mut().now_or_never().is_none());
                        rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
                        fastrace::local::LocalSpan::add_event(fastrace::Event::new("test.before_collection"));
                        assert_eq!(meta.await.unwrap(), metadata);
                        witness.await.unwrap();
                    }
                    .in_span(Span::enter_with_local_parent("test.unpolled_metadata"))
                    .await;
                    // Reuse the worker cancellation fixture's gate: occupy its sole
                    // worker while a real read is accepted behind it in the queue.
                    let pool = crate::driver::blocking().unwrap();
                    let (release_tx, release_rx) = mpsc::channel();
                    let mut gate = Box::pin(crate::blocking_io::execute(pool, (), move |_| {
                        Ok(move || release_rx.recv().map_err(io::Error::other))
                    }));
                    assert!(gate.as_mut().now_or_never().is_none());
                    let owner = Rc::new(());
                    let buffer = LocalBuf {
                        bytes: vec![0xcc; 4],
                        owner: owner.clone(),
                        owner_thread: std::thread::current().id(),
                    };
                    let mut read = Box::pin(file.read_at(buffer, 0));
                    assert!(read.as_mut().now_or_never().is_none());
                    drop(read);
                    // The cancelled caller no longer owns a future, but its accepted
                    // worker operation still owns this !Send buffer on the runtime.
                    assert_eq!(Rc::strong_count(&owner), 2);
                    drop(Span::enter_with_local_parent("storage.test.after_cancel"));
                    release_tx.send(()).unwrap();
                    gate.await.0.unwrap();
                    // This job follows the abandoned read on the one-worker queue.
                    assert_eq!(file.metadata().await.unwrap().length, length as u64);
                    assert_eq!(Rc::strong_count(&owner), 1);
                    assert_eq!(std::fs::read(&path).unwrap(), expected);
                }
            }
            .in_span(root),
        );
        fastrace::flush();
        println!("STORAGE_TRACE_PASS requested={backend:?} selected={selected} collector={collecting}");
        let records = records.lock().unwrap();
        let spans: Vec<_> = records
            .iter()
            .filter(|span| span.trace_id == context.trace_id)
            .collect();
        if !collecting {
            // Library instrumentation alone does not force the optional collector.
            assert!(spans.is_empty());
            continue;
        }
        let root = spans.iter().find(|span| span.name == "runtime.storage.test").unwrap();
        let exact: Vec<_> = spans.iter().filter(|span| span.name == "storage.read_exact").collect();
        assert_eq!(exact.len(), 1, "short-read retries must share one logical span");
        assert_eq!(property(exact[0], "io.status"), Some("completed"));
        assert_eq!(property(exact[0], "io.backend"), Some(selected));
        assert_eq!(
            property(exact[0], "io.completed_bytes")
                .unwrap()
                .parse::<usize>()
                .unwrap(),
            length
        );
        assert!(
            !spans
                .iter()
                .any(|span| span.name == "storage.read" && span.parent_id == exact[0].span_id)
        );
        let checks: Vec<_> = spans
            .iter()
            .filter(|s| s.name == "storage.metadata" && s.parent_id == exact[0].span_id)
            .collect();
        assert_eq!(checks.len(), 2);
        let job_for = |parent_id| {
            let mut jobs = spans
                .iter()
                .copied()
                .filter(|s| s.name == "runtime.blocking_job" && s.parent_id == parent_id);
            let job = jobs.next().expect("worker child");
            assert!(jobs.next().is_none());
            job
        };
        let event_time = |span: &SpanRecord, name: &str| {
            let mut events = span.events.iter().filter(|e| e.name == name);
            let time = events.next().expect("handoff event").timestamp_unix_ns;
            assert!(events.next().is_none());
            time
        };
        for check in checks {
            assert_eq!(property(check, "io.backend"), Some("worker"));
            let job = job_for(check.span_id);
            let start = event_time(job, "worker.started");
            let ready = event_time(job, "worker.result_ready");
            let collected = event_time(job, "runtime.collected");
            assert!(check.begin_time_unix_ns <= job.begin_time_unix_ns && job.begin_time_unix_ns <= start);
            assert!(start <= ready && ready <= collected && collected <= check.begin_time_unix_ns + check.duration_ns);
        }

        for span in spans
            .iter()
            .filter(|span| span.name.starts_with("storage.") && span.name != "storage.test.after_cancel")
        {
            assert_eq!(property(span, "io.scope"), Some("caller_wait"));
            if span.parent_id != root.span_id {
                assert_eq!(span.name, "storage.metadata");
                assert!(
                    span.parent_id == exact[0].span_id
                        || spans
                            .iter()
                            .any(|s| { s.span_id == span.parent_id && s.name == "test.unpolled_metadata" }),
                    "I/O parent leaked across a poll"
                );
            }
            assert!(
                !span
                    .properties
                    .iter()
                    .any(|(key, value)| key.contains("path") || value.contains(path.to_str().unwrap()))
            );
        }
        assert!(
            spans
                .iter()
                .any(|span| span.name == "storage.read" && property(span, "io.status") == Some("error"))
        );
        assert!(
            spans
                .iter()
                .any(|span| span.name == "storage.open" && property(span, "io.status") == Some("error"))
        );
        assert!(
            spans
                .iter()
                .any(|span| span.name == "storage.read" && property(span, "io.backend") == Some("std"))
        );
        let flush = spans.iter().find(|span| span.name == "storage.flush").unwrap();
        assert_eq!(property(flush, "io.durable"), Some("false"));
        let cancelled: Vec<_> = spans
            .iter()
            .filter(|span| property(span, "io.status") == Some("cancelled"))
            .collect();
        assert_eq!(cancelled.len(), usize::from(backend == crate::Backend::Poll));
        for span in cancelled {
            assert_eq!(span.name, "storage.read");
            assert_eq!(property(span, "io.completed_bytes"), None);
            assert!(
                event_time(job_for(span.span_id), "worker.result_ready") >= span.begin_time_unix_ns + span.duration_ns
            );
        }
        if backend == crate::Backend::Poll {
            let held = spans.iter().find(|s| s.name == "test.unpolled_metadata").unwrap();
            let metadata = spans
                .iter()
                .find(|s| s.parent_id == held.span_id && s.name == "storage.metadata")
                .unwrap();
            let job = job_for(metadata.span_id);
            let before = event_time(held, "test.before_collection");
            assert!(event_time(job, "worker.result_ready") <= before && before <= event_time(job, "runtime.collected"));
            let after = spans
                .iter()
                .find(|span| span.name == "storage.test.after_cancel")
                .unwrap();
            assert_eq!(after.parent_id, root.span_id);
        }
    }
}
