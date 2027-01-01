//! A small application-owned client for host spans and native GPU event durations.
//!
//! CPU: cargo run -p clumsy-tensor --example trace_probe --no-default-features \
//!        --features fastrace,fast-cpu-compile
//! CUDA/HIP/WGPU: enable the backend and its kernel images, then set CLUMSY_DEVICE.
//! See docs/src/development/profiling.md for the native setup commands.
//! Set CLUMSY_TRACE_FILE=./trace.jsonl to also stream full records to a new file.
//! Set CLUMSY_TRACE_PERFETTO=./trace.pftrace for a finished Perfetto recording.
//!
//! A library's fastrace feature only adds instrumentation. This example's dev
//! dependency enables collection; downstream applications enable fastrace/enable.
//! Device durations come from GPU events or pass timestamps, not host spans.
use clumsy_tensor::{
    Device,
    Result,
    Tensor,
    profiling::{
        self,
        TraceProbe,
        fastrace,
        perfetto,
    },
};
use fastrace::collector::Config;

fn main() -> Result<()> {
    // The reporter receives owned records on its collector thread. Only the
    // calling thread ever probes native events or touches GPU stream handles.
    let probe = TraceProbe::from_env(128)?;
    let export = if let Some(path) = std::env::var_os("CLUMSY_TRACE_PERFETTO") {
        let (reporter, capture) = perfetto::capture();
        fastrace::set_reporter(probe.reporter(reporter), Config::default());
        Some((capture, path))
    } else {
        fastrace::set_reporter(probe.clone(), Config::default());
        None
    };
    let device = Device::from_env()?;
    println!("Source: clumsy-tensor/examples/trace_probe.rs");
    let (result, native) = clumsy_tensor::block_on(async {
        let result = workload(&device).await;
        // The entrypoint supplies the trace scope and flushes after teardown.
        // The final readback collects WGPU passes. Drain CUDA/HIP events too.
        let native = profiling::drain_gpu().await;
        (result, native)
    });
    if let Some((capture, path)) = export {
        capture.finish().write_file(path)?;
    }
    let mut snapshot = probe.snapshot();
    snapshot.host.sort_by_key(|span| std::cmp::Reverse(span.total_ns));
    snapshot.gpu.sort_by_key(|span| std::cmp::Reverse(span.total_ns));
    println!("Host spans (inclusive lifetimes; nested spans overlap):");
    println!("  count     total ms      mean ms       max ms  operation");
    for row in &snapshot.host {
        println!(
            "  {:5} {:12.3} {:12.3} {:12.3}  {}",
            row.count,
            row.total_ns as f64 / 1e6,
            row.total_ns as f64 / row.count as f64 / 1e6,
            row.max_ns as f64 / 1e6,
            row.name,
        );
    }
    println!("GPU time (native intervals; overlapping streams are not wall time):");
    if snapshot.gpu.is_empty() {
        println!("  No completed GPU samples. CPU and WGPU without timestamps have host spans only.");
    }
    for row in &snapshot.gpu {
        println!(
            "  {} / device {} / owner {} / stream {}: {} {} count={} total={:.3} ms mean={:.3} ms max={:.3} ms",
            row.backend.as_deref().unwrap_or("?"),
            row.device.as_deref().unwrap_or("?"),
            row.owner.as_deref().unwrap_or("?"),
            row.stream.as_deref().unwrap_or("?"),
            row.kind.as_deref().unwrap_or("?"),
            row.operation,
            row.count,
            row.total_ns as f64 / 1e6,
            row.total_ns as f64 / row.count as f64 / 1e6,
            row.max_ns as f64 / 1e6,
        );
    }
    println!("CUDA/HIP event accounting: {native:?}");
    println!("Reporter accounting: {:?}", snapshot.stats);
    if let Some(file) = probe.file_status() {
        println!("Raw trace file: {file:?}");
    }
    result
}

async fn workload(device: &Device) -> Result<()> {
    let input = vec![1f32; 4096];
    let mut value = Tensor::from_slice_on(&input, &[input.len()], device).await?;
    let bias = Tensor::from_slice_on(&[10f32], &[], device).await?;
    // Two iterations of -(x + 10) recover x. This gives two operation groups
    // while letting us check the exact result independently of instrumentation.
    for _ in 0..16 {
        value = value.add(&bias).await?.neg().await?;
    }
    fastrace::local::LocalSpan::add_event(
        fastrace::Event::new("readback").with_property(|| ("elements", input.len().to_string())),
    );
    let host = value.to_device(&Device::Cpu).await?;
    assert_eq!(host.as_slice::<f32>()?, input.as_slice());
    Ok(())
}
