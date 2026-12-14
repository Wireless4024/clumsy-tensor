//! Explicit native qualification using the same completion_work kernel fixture.
use super::*;
use clumsy_gpu_driver::profiling::{
    drain_gpu,
    gpu_span,
    probe_gpu,
    suppress_gpu,
};
use fastrace::{
    Span,
    collector::{
        Config,
        SpanContext,
        TestReporter,
    },
};

// fastrace owns one reporter per process. Serialize the CUDA/HIP variants when
// both are built into this integration-test binary.
static REPORTER: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn contract<B: GpuBackend>(image: &str, launch: Launch<B>) -> Result<()> {
    let _reporter = REPORTER.lock().unwrap();
    let (reporter, records) = TestReporter::new();
    fastrace::set_reporter(reporter, Config::default());
    let device = Device::<B>::new(0)?;
    let stream = device.new_stream()?;
    let weak_device = Rc::downgrade(&device);
    let weak_stream = Rc::downgrade(&stream);
    let module = unsafe { Module::<B>::load(&device, std::fs::read(image).expect("explicit completion fixture"))? };
    let mut output = unsafe { stream.alloc::<u32>(1)? };

    let mut start = device.timing_event()?;
    let mut end = device.timing_event()?;
    assert!(
        start.try_elapsed_ms(&end).is_err(),
        "unrecorded timing must be rejected"
    );
    let no_timing = device.new_event(false)?;
    assert!(start.try_elapsed_ms(&no_timing).is_err());
    let alien = Device::<B>::new(0)?.timing_event()?;
    assert!(
        start.try_elapsed_ms(&alien).is_err(),
        "same ordinal is not the same execution owner"
    );
    drop(alien);
    drop(no_timing);

    start.record(&stream)?;
    launch(&stream, &module, &mut output, 40_000_000, 7)?;
    end.record(&stream)?;
    assert!(
        start.try_elapsed_ms(&end)?.is_none(),
        "the native fixture must exercise pending readiness without synchronization"
    );

    let root = Span::root("native GPU trace", SpanContext::random());
    let root_context = SpanContext::from_span(&root).expect("enable fastrace/enable for native tracing qualification");
    let parent = root.set_local_parent();
    {
        let mut gpu = gpu_span(&stream, "kernel", "completion_work");
        let result = launch(&stream, &module, &mut output, 2_000_000, 13);
        if result.is_err() {
            gpu.submission_failed();
        }
        result?;
    }
    let pending = probe_gpu();
    assert_eq!(
        pending.pending, 1,
        "timing must remain pending behind the long preceding kernel"
    );
    drop(parent);
    drop(root);
    fastrace::flush();
    let drained = clumsy_runtime::block_on(drain_gpu());
    assert_eq!(drained.pending, 0);
    assert_eq!(drained.completed, pending.completed + 1);
    assert_eq!(drained.errors, pending.errors);
    fastrace::flush();
    let measured = start.try_elapsed_ms(&end)?.expect("completed event interval");
    assert!(measured.is_finite() && measured > 0.0);
    assert_eq!(stream.clone_dtoh(&output)?, [expected(13, 2_000_000)]);
    {
        let records = records.lock();
        let spans: Vec<_> = records
            .iter()
            .filter(|span| span.name == "gpu.completion" && span.trace_id == root_context.trace_id)
            .collect();
        assert_eq!(spans.len(), 1);
        let span = spans[0];
        assert_eq!(span.parent_id, root_context.span_id);
        let value = |key: &str| {
            span.properties
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value.as_ref())
        };
        assert_eq!(value("gpu.status"), Some("completed"));
        assert_eq!(value("gpu.kind"), Some("kernel"));
        assert_eq!(value("gpu.operation"), Some("completion_work"));
        assert_eq!(value("gpu.backend"), Some(B::BACKEND.name()));
        let gpu_ns = value("gpu.elapsed_ns").unwrap().parse::<u64>().unwrap();
        assert!(gpu_ns > 0);
        // The traced kernel does 1/20 of the preceding work. A deliberately
        // broad ratio rejects reporting the queue wait as its device interval.
        assert!(
            (gpu_ns as f64) < f64::from(measured) * 1_000_000.0 / 2.0,
            "GPU duration must exclude the preceding 40M-iteration queue wait"
        );
        std::println!(
            "GPU_TRACE_INTERVAL {}: gpu_ns={gpu_ns}, host_ns={}, preceding_ms={measured}",
            B::BACKEND.name(),
            span.duration_ns
        );
    }

    let root = Span::root("native graph trace", SpanContext::random());
    let graph_context = SpanContext::from_span(&root).unwrap();
    let parent = root.set_local_parent();
    let before = probe_gpu();
    stream.begin_capture(B::CAPTURE_THREAD_LOCAL)?;
    {
        let _gpu = gpu_span(&stream, "kernel", "captured.kernel");
        launch(&stream, &module, &mut output, 2_000_000, 17)?;
    }
    let graph = stream.end_capture()?.instantiate()?;
    assert_eq!(probe_gpu().skipped_capture, before.skipped_capture + 1);
    unsafe {
        graph.launch(&stream)?;
    }
    drop(parent);
    drop(root);
    clumsy_runtime::block_on(drain_gpu());
    fastrace::flush();
    assert_eq!(stream.clone_dtoh(&output)?, [expected(17, 2_000_000)]);
    {
        let records = records.lock();
        let spans: Vec<_> = records
            .iter()
            .filter(|span| span.name == "gpu.completion" && span.trace_id == graph_context.trace_id)
            .collect();
        assert_eq!(spans.len(), 1, "capture must emit only the aggregate replay interval");
        assert!(
            spans[0]
                .properties
                .iter()
                .any(|(key, value)| key == "gpu.operation" && value == "graph.replay")
        );
        assert!(spans[0].properties.iter().any(|(key, _)| key == "gpu.elapsed_ns"));
    }

    let root = Span::root("suppressed native trace", SpanContext::random());
    let parent = root.set_local_parent();
    let before = probe_gpu();
    {
        let _suppressed = suppress_gpu();
        let _gpu = gpu_span(&stream, "kernel", "suppressed.kernel");
        launch(&stream, &module, &mut output, 2_000_000, 19)?;
    }
    assert_eq!(probe_gpu(), before, "suppressed work must not add timing samples");
    drop(parent);
    drop(root);
    assert_eq!(stream.clone_dtoh(&output)?, [expected(19, 2_000_000)]);

    {
        use clumsy_gpu_driver::TransferPool;
        let pool = TransferPool::new(stream.clone(), 16, 1)?;
        let mut host = pool.acquire(16)?;
        host.as_bytes_mut().copy_from_slice(&[7u8; 16]);
        let destination = unsafe { stream.alloc::<u8>(16)? };
        let retained_destination = destination.clone();
        let root = Span::root("native cancelled transfer waiter", SpanContext::random());
        let transfer_context = SpanContext::from_span(&root).unwrap();
        let parent = root.set_local_parent();
        launch(&stream, &module, &mut output, 40_000_000, 23)?;
        let transfer = pool.upload(host, destination)?;
        if device.completion_mode() == CompletionMode::Cooperative {
            assert_eq!(
                probe_gpu().pending,
                1,
                "copy timing must be pending behind preceding work"
            );
        }
        drop(transfer);
        drop(parent);
        drop(root);
        clumsy_runtime::block_on(drain_gpu());
        fastrace::flush();
        assert_eq!(pool.stats().checked_out, 0);
        assert_eq!(stream.clone_dtoh(&retained_destination)?, [7u8; 16]);
        {
            let records = records.lock();
            let spans: Vec<_> = records
                .iter()
                .filter(|span| span.trace_id == transfer_context.trace_id)
                .collect();
            let gpu: Vec<_> = spans.iter().filter(|span| span.name == "gpu.completion").collect();
            assert_eq!(gpu.len(), 1);
            for (key, expected) in [
                ("gpu.kind", "transfer"),
                ("gpu.operation", "copy.h2d"),
                ("gpu.direction", "h2d"),
                ("gpu.bytes", "16"),
                ("gpu.status", "completed"),
            ] {
                assert!(
                    gpu[0]
                        .properties
                        .iter()
                        .any(|(name, value)| name == key && value == expected)
                );
            }
            assert!(gpu[0].properties.iter().any(|(key, _)| key == "gpu.elapsed_ns"));
            let waits: Vec<_> = spans.iter().filter(|span| span.name == "gpu.transfer.wait").collect();
            assert_eq!(waits.len(), 1);
            let (status, cleanup) = if device.completion_mode() == CompletionMode::Cooperative {
                ("cancelled", "drained")
            } else {
                ("completed", "none")
            };
            assert!(
                waits[0]
                    .properties
                    .iter()
                    .any(|(key, value)| key == "io.status" && value == status)
            );
            assert!(
                waits[0]
                    .properties
                    .iter()
                    .any(|(key, value)| key == "io.cleanup" && value == cleanup)
            );
            assert!(!waits[0].properties.iter().any(|(key, _)| key == "gpu.elapsed_ns"));
        }

        let root = Span::root("native completed download", SpanContext::random());
        let download_context = SpanContext::from_span(&root).unwrap();
        let parent = root.set_local_parent();
        let transfer = pool.download(pool.acquire(16)?, retained_destination)?;
        drop(parent);
        let (host, destination) = clumsy_runtime::block_on(transfer)?;
        assert_eq!(host.as_bytes(), &[7u8; 16]);
        drop(host);
        drop(destination);
        drop(root);
        clumsy_runtime::block_on(drain_gpu());
        fastrace::flush();
        {
            let records = records.lock();
            let spans: Vec<_> = records
                .iter()
                .filter(|span| span.trace_id == download_context.trace_id)
                .collect();
            let gpu: Vec<_> = spans.iter().filter(|span| span.name == "gpu.completion").collect();
            assert_eq!(gpu.len(), 1);
            assert!(
                gpu[0]
                    .properties
                    .iter()
                    .any(|(key, value)| key == "gpu.direction" && value == "d2h")
            );
            assert!(
                gpu[0]
                    .properties
                    .iter()
                    .any(|(key, value)| key == "gpu.bytes" && value == "16")
            );
            let waits: Vec<_> = spans.iter().filter(|span| span.name == "gpu.transfer.wait").collect();
            assert_eq!(waits.len(), 1);
            assert!(
                waits[0]
                    .properties
                    .iter()
                    .any(|(key, value)| key == "io.status" && value == "completed")
            );
            assert!(
                waits[0]
                    .properties
                    .iter()
                    .any(|(key, value)| key == "io.completed_bytes" && value == "16")
            );
        }

        let root = Span::root("native empty transfer", SpanContext::random());
        let empty_context = SpanContext::from_span(&root).unwrap();
        let parent = root.set_local_parent();
        let before = probe_gpu();
        let transfer = pool.upload(pool.acquire(0)?, unsafe { stream.alloc::<u8>(0)? })?;
        drop(parent);
        drop(clumsy_runtime::block_on(transfer)?);
        drop(root);
        let after = clumsy_runtime::block_on(drain_gpu());
        fastrace::flush();
        assert_eq!(after.completed, before.completed, "empty copies need no timing events");
        let records = records.lock();
        assert!(
            !records
                .iter()
                .any(|span| span.trace_id == empty_context.trace_id && span.name == "gpu.completion")
        );
        let wait = records
            .iter()
            .find(|span| span.trace_id == empty_context.trace_id && span.name == "gpu.transfer.wait")
            .unwrap();
        assert!(
            wait.properties
                .iter()
                .any(|(key, value)| key == "io.completed_bytes" && value == "0")
        );
    }
    drop(graph);
    drop(start);
    drop(end);
    drop(output);
    drop(module);
    drop(stream);
    assert!(
        weak_stream.upgrade().is_none(),
        "pending trace records must not create an owner cycle"
    );
    drop(device);
    assert!(weak_device.upgrade().is_none());
    assert_eq!(probe_gpu().pending, 0);
    std::println!(
        "GPU_TRACE_PASS {}: pending-ready duration, late parent, capture/replay, suppression, numerical parity, transfer outcomes when enabled, owner teardown",
        B::BACKEND.name()
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires fastrace/enable and an explicitly built CUDA completion fixture"]
fn cuda_gpu_trace() -> Result<()> {
    contract(
        &std::env::var("CLUMSY_COMPLETION_CUDA_IMAGE").expect("CUDA fixture path"),
        cuda_launch,
    )
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires fastrace/enable and an explicitly built HIP completion fixture"]
fn hip_gpu_trace() -> Result<()> {
    contract(
        &std::env::var("CLUMSY_COMPLETION_HIP_IMAGE").expect("HIP fixture path"),
        hip_launch,
    )
}
