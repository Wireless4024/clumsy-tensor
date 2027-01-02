//! Host traces retain async parentage and application results; GPU fixtures are opt-in.
#![cfg(feature = "fastrace")]
use clumsy_tensor::{
    Device,
    Tensor,
    profiling,
};
use fastrace::{
    Span,
    collector::{
        Config,
        Reporter,
        SpanContext,
        SpanRecord,
    },
    future::FutureExt,
};
use std::sync::{
    Arc,
    Mutex,
};

static SESSION: Mutex<()> = Mutex::new(());

struct RecordingReporter(Arc<Mutex<Vec<SpanRecord>>>);
impl Reporter for RecordingReporter {
    fn report(&mut self, spans: Vec<SpanRecord>) {
        self.0.lock().unwrap().extend(spans);
    }
}

fn is_kernel_completion(span: &SpanRecord) -> bool {
    span.name == "gpu.completion"
        && span
            .properties
            .iter()
            .any(|(key, value)| key == "gpu.kind" && value == "kernel")
}

fn report(device: Device, backend: &str) {
    let _session = SESSION.lock().unwrap();
    let records = Arc::new(Mutex::new(Vec::new()));
    fastrace::set_reporter(RecordingReporter(records.clone()), Config::default());
    let context = SpanContext::random();
    clumsy_runtime::block_on(
        async {
            // One unused element distinguishes backing storage from the visible view.
            let a = Tensor::from_slice(&[0f32, 1., 2., 3.], &[4])
                .unwrap()
                .narrow(0, 1, 3)
                .unwrap()
                .to_device(&device)
                .await
                .unwrap();
            clumsy_runtime::yield_now().await;
            let b = Tensor::from_slice(&[10f32], &[])
                .unwrap()
                .to_device(&device)
                .await
                .unwrap();
            let wrong = Tensor::from_slice(&[1u8], &[])
                .unwrap()
                .to_device(&device)
                .await
                .unwrap();
            assert!(a.add(&wrong).await.is_err());
            let result = b
                .add(&a)
                .await
                .unwrap()
                .neg()
                .await
                .unwrap()
                .to_device(&Device::Cpu)
                .await
                .unwrap();
            assert_eq!(result.as_slice::<f32>().unwrap(), &[-11., -12., -13.]);
            if backend == "cpu" {
                use clumsy_tensor::{
                    TensorMut,
                    optim::AdamWUpdate,
                };
                a.div_custom(&b, clumsy_compute::ops::Policy::Full).await.unwrap();
                b.map_binary(&a, &clumsy_compute::ops::Sub).await.unwrap();
                let lhs = Tensor::from_slice(&[1f32, 2.], &[1, 2]).unwrap();
                let rhs = Tensor::from_slice(&[3f32, 4.], &[2, 1]).unwrap();
                lhs.matmul(&rhs, None).await.unwrap();
                let matrix = Tensor::from_slice(&[1f32, 2., 3., 4.], &[2, 2]).unwrap();
                clumsy_tensor::operation::linalg::gemm(&matrix, &rhs, clumsy_tensor::Gemm::default())
                    .await
                    .unwrap();
                let mut p = TensorMut::full(1f32, &[3], &device).await.unwrap();
                let mut m = TensorMut::full(0f32, &[3], &device).await.unwrap();
                let mut v = TensorMut::full(0f32, &[3], &device).await.unwrap();
                AdamWUpdate::new(&Default::default(), 1)
                    .unwrap()
                    .apply(&mut p, &mut m, &mut v, &a)
                    .await
                    .unwrap();
            }
            assert_eq!(profiling::drain_gpu().await.pending, 0);
        }
        .in_span(Span::root("clumsy.test.tensor", context)),
    );
    fastrace::flush();
    let records = records.lock().unwrap();
    let spans: Vec<_> = records
        .iter()
        .filter(|span| span.trace_id == context.trace_id)
        .collect();
    let root = spans.iter().find(|span| span.name == "clumsy.test.tensor").unwrap();
    let values = |name: &str, key: &str| {
        let mut values = Vec::new();
        for span in spans.iter().filter(|span| span.name == name) {
            let mut properties = span.properties.iter().filter(|(k, _)| k == key);
            let (_, value) = properties.next().unwrap_or_else(|| panic!("missing {key}: {span:?}"));
            assert!(properties.next().is_none(), "duplicate {key}: {span:?}");
            values.push(value.as_ref());
        }
        values.sort_unstable();
        values
    };
    assert_eq!(values("clumsy_tensor::tensor::add", "elements"), ["1", "3"]);
    assert_eq!(values("clumsy_tensor::tensor::apply", "elements"), ["3"]);
    assert_eq!(
        values("clumsy_tensor::tensor::to_device", "backing_bytes"),
        ["1", "12", "16", "4"]
    );
    if backend == "cpu" {
        assert_eq!(values("clumsy_tensor::tensor::div_custom", "elements"), ["3"]);
        assert_eq!(values("clumsy_tensor::tensor::map_binary", "elements"), ["1"]);
        assert_eq!(values("clumsy_tensor::nn::matmul", "elements"), ["2"]);
        assert_eq!(values("clumsy_tensor::nn::gemm", "elements"), ["4"]);
        assert_eq!(values("clumsy_tensor::optim::apply", "elements"), ["3"]);
    }
    for span in spans
        .iter()
        .filter(|span| span.name.starts_with("clumsy_tensor::tensor::"))
    {
        assert_eq!(
            span.parent_id, root.span_id,
            "operation lost its async parent: {span:?}"
        );
    }
    if backend != "cpu" {
        let launches = spans.iter().filter(|span| {
            matches!(
                span.name.as_ref(),
                "clumsy_kernels::Modules::launch" | "clumsy_kernels::Modules::launch_resolved"
            )
        });
        assert_eq!(launches.count(), 2, "expected two host launches");
        let kernels: Vec<_> = spans.iter().filter(|span| is_kernel_completion(span)).collect();
        assert_eq!(kernels.len(), 2, "each submitted kernel needs one completion record");
        for kernel in kernels {
            let submission = spans.iter().find(|s| s.span_id == kernel.parent_id).unwrap();
            assert!(
                kernel
                    .properties
                    .iter()
                    .any(|(key, value)| key == "gpu.operation" && value == &submission.name),
                "completion {kernel:?} did not match its submitting entry {submission:?}"
            );
            assert!(
                kernel
                    .properties
                    .iter()
                    .any(|(key, value)| key == "gpu.backend" && value == backend)
            );
            assert!(
                kernel
                    .properties
                    .iter()
                    .any(|(key, value)| key == "gpu.status" && value == "completed"),
                "device timing failed: {kernel:?}"
            );
            let elapsed = kernel
                .properties
                .iter()
                .find(|(key, _)| key == "gpu.elapsed_ns")
                .unwrap();
            elapsed
                .1
                .parse::<u64>()
                .expect("device duration must be numeric nanoseconds");
        }
    }
}

#[test]
fn cpu_report_preserves_values_errors_call_counts_and_parentage() {
    report(Device::Cpu, "cpu");
}

#[test]
fn cpu_fp8_report_preserves_values_errors_and_nested_parentage() {
    use clumsy_tensor::{
        F8E4M3FN,
        Fp8Scale,
    };

    let _session = SESSION.lock().unwrap();
    let records = Arc::new(Mutex::new(Vec::new()));
    fastrace::set_reporter(RecordingReporter(records.clone()), Config::default());
    let context = SpanContext::random();
    clumsy_runtime::block_on(
        async {
            // Row maxima give exact scales 1 and 1/2; identity weights preserve the input.
            let input = Tensor::from_slice(&[448f32, 0., 0., 224.], &[2, 2]).unwrap();
            let one = F8E4M3FN::from_bits(0x38);
            let zero = F8E4M3FN::from_bits(0);
            let identity = clumsy_tensor::quantized::with_fp8_scale(
                &Tensor::from_slice(&[one, zero, zero, one], &[2, 2]).unwrap(),
                1.,
            )
            .await
            .unwrap();
            let result = clumsy_tensor::operation::linalg::scaled_mm(&input, &identity, Fp8Scale::DynamicRows)
                .in_span(Span::enter_with_local_parent("clumsy.test.fp8.success"))
                .await
                .unwrap();
            assert_eq!(result.as_slice::<f32>().unwrap(), &[448., 0., 0., 224.]);
            clumsy_runtime::yield_now().await;
            assert!(
                clumsy_tensor::operation::linalg::scaled_mm(&input, &identity, Fp8Scale::DynamicGroups)
                    .in_span(Span::enter_with_local_parent("clumsy.test.fp8.invalid"))
                    .await
                    .is_err()
            );
        }
        .in_span(Span::root("clumsy.test.fp8", context)),
    );
    fastrace::flush();
    let records = records.lock().unwrap();
    let root = records.iter().find(|span| span.name == "clumsy.test.fp8").unwrap();
    assert_eq!(root.trace_id, context.trace_id);
    let matmuls: Vec<_> = records
        .iter()
        .filter(|span| span.name == "clumsy_tensor::nn::matmul_fp8")
        .collect();
    assert_eq!(
        matmuls.len(),
        2,
        "successful and rejected FP8 calls must both be recorded"
    );
    let successful = records
        .iter()
        .find(|span| span.name == "clumsy.test.fp8.success")
        .unwrap();
    let invalid = records
        .iter()
        .find(|span| span.name == "clumsy.test.fp8.invalid")
        .unwrap();
    for caller in [successful, invalid] {
        assert_eq!(caller.trace_id, context.trace_id);
        assert_eq!(caller.parent_id, root.span_id);
        assert_eq!(
            matmuls.iter().filter(|span| span.parent_id == caller.span_id).count(),
            1,
            "each FP8 call must retain its caller context"
        );
    }
    for span in &matmuls {
        assert_eq!(
            span.trace_id, context.trace_id,
            "FP8 call lost its trace across a yield"
        );
    }
    let grids: Vec<_> = records
        .iter()
        .filter(|span| span.name == "clumsy_tensor::quantized::quantize_fp8_grid")
        .collect();
    assert_eq!(grids.len(), 1, "the invalid policy must fail before grid encoding");
    assert_eq!(grids[0].trace_id, context.trace_id);
    assert_eq!(
        grids[0].parent_id,
        matmuls
            .iter()
            .find(|span| span.parent_id == successful.span_id)
            .unwrap()
            .span_id,
        "grid encoding must belong to the successful FP8 call"
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn cuda_report_covers_async_dispatches() {
    let device = Device::cuda_with_images(0, native_images()).unwrap();
    report(device.clone(), "CUDA");
    prepared_timing_suppresses_gpu_events(device);
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires a HIP device and the pointwise artifacts"]
fn hip_report_covers_async_dispatches() {
    let device = Device::hip_with_images(0, native_images()).unwrap();
    report(device.clone(), "HIP");
    prepared_timing_suppresses_gpu_events(device);
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires CLUMSY_DEVICE=wgpu and unary shaders"]
fn wgpu_passes_reach_the_probe_at_readback_and_teardown() -> clumsy_tensor::Result<()> {
    let _session = SESSION.lock().unwrap();
    let probe = profiling::TraceProbe::new(128);
    let records = Arc::new(Mutex::new(Vec::new()));
    fastrace::set_reporter(probe.reporter(RecordingReporter(records.clone())), Config::default());
    let device = Device::from_env()?;
    let Device::Dynamic(owner) = &device else {
        panic!("select the WGPU provider")
    };
    let features = clumsy_wgpu_backend::device_features(owner.erased()).unwrap();
    let timed = features.contains(clumsy_wgpu_backend::TIMESTAMP_QUERY);
    clumsy_tensor::block_on(async {
        let input = Tensor::from_slice_on(&[1f32; 4096], &[4096], &device).await?;
        let output = input.neg().await?.neg().await?;
        assert_eq!(output.to_device(&Device::Cpu).await?.as_slice::<f32>()?, &[1.; 4096]);
        // No waiter for the last pass. The owner itself outlives the runtime.
        drop(output.neg().await?);
        anyhow::Ok(())
    })?;
    let snapshot = probe.snapshot();
    assert!(
        snapshot
            .host
            .iter()
            .any(|row| row.name == "wgpu.encode" && row.count == 3)
    );
    assert!(snapshot.host.iter().any(|row| row.name == "wgpu.submit"));
    let records = records.lock().unwrap();
    let prepares: Vec<_> = records.iter().filter(|s| s.name == "wgpu.prepare").collect();
    assert_eq!(prepares.len(), 3);
    let mut packets = Vec::new();
    for prepare in prepares {
        assert!(
            prepare
                .properties
                .iter()
                .any(|(key, value)| key == "wgpu.entry" && value == "clumsy_neg_f32_contiguous")
        );
        for name in ["wgpu.validate", "wgpu.packet_buffer", "wgpu.bind_group"] {
            let mut children = records
                .iter()
                .filter(|s| s.parent_id == prepare.span_id && s.name == name);
            let child = children.next().unwrap_or_else(|| panic!("missing {name}"));
            assert!(children.next().is_none(), "duplicate {name}");
            if name == "wgpu.packet_buffer" {
                let (_, action) = child.properties.iter().find(|(key, _)| key == "wgpu.packet").unwrap();
                packets.push(action.as_ref());
            }
        }
    }
    packets.sort_unstable();
    if features.contains(clumsy_wgpu_backend::SHADER_PASSTHROUGH) {
        assert_eq!(packets, ["create", "reuse", "reuse"]);
    } else {
        assert_eq!(packets, ["create"; 3]);
    }
    assert_eq!(snapshot.stats.gpu_errors, 0);
    assert_eq!(snapshot.stats.gpu_missing_elapsed, 0);
    assert_eq!(snapshot.stats.gpu_samples, if timed { 3 } else { 0 });
    for row in snapshot.gpu {
        assert_eq!(row.backend.as_deref(), Some("wgpu"));
        assert_eq!(row.kind.as_deref(), Some("kernel"));
        assert!(row.owner.is_some() && row.stream.is_some() && row.total_ns > 0);
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn prepared_timing_suppresses_gpu_events(device: Device) {
    use clumsy_tensor::{
        TensorMut,
        operation::kernel::Kernel,
    };
    let _session = SESSION.lock().unwrap();
    let records = Arc::new(Mutex::new(Vec::new()));
    fastrace::set_reporter(RecordingReporter(records.clone()), Config::default());
    let context = SpanContext::random();
    clumsy_runtime::block_on(
        async {
            let x = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[4], &device).await.unwrap();
            let y = Tensor::from_slice_on(&[0.5f32, 1., 1.5, 2.], &[4], &device)
                .await
                .unwrap();
            let mut output = TensorMut::from_slice_on(&[f32::NAN; 4], &[4], &device).await.unwrap();
            let observed = output.to_tensor();
            let layout = clumsy_kernels::binary::prepare(x.layout(), y.layout()).unwrap();
            let work = layout.work::<f32>().unwrap();
            let entry = clumsy_kernels::binary::exports::clumsy_add_f32_contiguous::TYPED;
            let kernel = Kernel::new(&device, &clumsy_kernels::BINARY, &entry);
            let mut outputs = [&mut output];
            let mut prepared = unsafe {
                kernel
                    .prepare_into(&[&x, &y], &mut outputs, &[], &work, |inputs, outputs, _| {
                        Ok(layout
                            .bind(
                                inputs[0].dense::<f32>()?,
                                inputs[1].dense::<f32>()?,
                                outputs[0].dense::<f32>()?,
                            )
                            .with_parameter(clumsy_compute::ops::Add))
                    })
                    .await
            }
            .unwrap();
            let before = profiling::drain_gpu().await;
            for repetitions in [3, 3] {
                let timing = prepared.time(repetitions).unwrap();
                assert!(timing.elapsed_ms.is_finite() && timing.elapsed_ms >= 0.0);
                assert_eq!(timing.repetitions, repetitions);
                assert_eq!(
                    profiling::probe_gpu(),
                    before,
                    "explicit timing must not insert telemetry events"
                );
            }
            // Ending the suppression scope must restore normal tracing.
            prepared.run().unwrap();
            let after = profiling::drain_gpu().await;
            assert_eq!(after.completed, before.completed + 1);
            drop(prepared);
            let actual = observed.to_device(&Device::Cpu).await.unwrap();
            assert_eq!(actual.as_slice::<f32>().unwrap(), [1.5, 3., 4.5, 6.]);
            profiling::drain_gpu().await;
        }
        .in_span(Span::root("clumsy.test.prepared_timing", context)),
    );
    fastrace::flush();
    let records = records.lock().unwrap();
    let kernels = records
        .iter()
        .filter(|span| span.trace_id == context.trace_id && is_kernel_completion(span))
        .count();
    assert_eq!(kernels, 1, "only the ordinary run should contribute GPU timing");
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn native_images() -> Vec<clumsy_kernels::Image> {
    std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES")
        .map(|path| {
            clumsy_kernels::Image::from_directory(std::path::Path::new(&path)).expect("read selected kernel images")
        })
        .unwrap_or_default()
}
