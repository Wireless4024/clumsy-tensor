#![cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_gpu_driver::{
    Buffer,
    Device,
    Error,
    GpuBackend,
    Module,
    Result,
    Stream,
};
use std::{
    rc::Rc,
    time::Instant,
};

type Launch<B> = fn(&Rc<Stream<B>>, &Module<B>, &Buffer<B, u32>, &mut Buffer<B, u32>, u32, u32) -> Result<()>;
fn expected(mut seed: u32, n: u32) -> u32 {
    for _ in 0..n {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
    }
    seed
}
fn contract<B: GpuBackend>(image: &str, launch: Launch<B>) -> Result<()> {
    let device = Device::<B>::new(0)?;
    let copy = device.new_stream()?;
    let compute = device.new_stream()?;
    let alien = Device::<B>::new(0)?.new_stream()?;
    let module = unsafe { Module::<B>::load(&device, std::fs::read(image).expect("explicit handoff fixture"))? };
    let mut weight = copy.clone_htod(&[29u32])?;
    let mut output = unsafe { compute.alloc::<u32>(1)? };
    let kind = weight.allocation().kind();
    let address = weight.device_ptr(&copy)?.0;
    assert!(weight.handoff(&alien).is_err());
    let alias = weight.clone();
    assert!(weight.handoff(&compute).is_err());
    weight.handoff(&copy)?;
    drop(alias);
    let weak = Rc::downgrade(weight.allocation());
    assert!(weight.handoff(&compute).is_err());
    drop(weak);
    let owner = copy.clone_htod(&[1u32, 2])?;
    let mut slice = owner.slice(1..2)?;
    drop(owner);
    assert!(slice.handoff(&compute).is_err());
    drop(slice);
    device.record_err::<()>(Err(Error::Invalid("recorded handoff preflight error")));
    assert!(weight.handoff(&compute).is_err());
    assert!(weight.device_ptr(&copy).is_ok());
    let source = copy.clone_htod(&[11u32])?;
    launch(&copy, &module, &source, &mut weight, 2_000_000, 3)?;
    let producing = copy.record_event()?;
    weight.handoff(&compute)?;
    assert!(!producing.query()?, "forward handoff must not wait on the host");
    assert_eq!(compute.clone_dtoh(&weight)?, [11 ^ expected(3, 2_000_000)]);
    compute.memcpy_htod(&mut weight, &[29])?;
    assert_eq!(weight.device_ptr(&compute)?.0, address);
    assert!(weight.device_ptr(&copy).is_err());
    assert_eq!(weight.allocation().kind(), kind);
    // Pending compute reads its weight at the END of the delay. The return-to-copy
    // dependency must finish that read before the overwrite with 31 becomes visible.
    launch(&compute, &module, &weight, &mut output, 2_000_000, 7)?;
    let pending = compute.record_event()?;
    let start = Instant::now();
    weight.handoff(&copy)?;
    let handoff_us = start.elapsed().as_secs_f64() * 1e6;
    assert!(!pending.query()?, "handoff must not drain the current native workload");
    copy.memcpy_htod(&mut weight, &[31])?;
    assert_eq!(compute.clone_dtoh(&output)?, [29 ^ expected(7, 2_000_000)]);
    assert_eq!(copy.clone_dtoh(&weight)?, [31]);
    // Repeated copy->compute->copy cycles preserve the allocation and both fences.
    for round in 0..32 {
        copy.memcpy_htod(&mut weight, &[round])?;
        weight.handoff(&compute)?;
        launch(&compute, &module, &weight, &mut output, 1000, round + 1)?;
        weight.handoff(&copy)?;
        copy.memcpy_htod(&mut weight, &[999])?;
        assert_eq!(compute.clone_dtoh(&output)?, [round ^ expected(round + 1, 1000)]);
        assert_eq!(weight.device_ptr(&copy)?.0, address);
    }
    let mut empty = unsafe { copy.alloc::<u8>(0)? };
    empty.handoff(&compute)?;
    assert!(empty.device_ptr(&copy).is_err());
    // A completed upload moves ownership without inserting a compute-stream wait
    // on unrelated uploads submitted after its recorded completion point.
    let mut scratch = unsafe { copy.alloc::<u32>(1)? };
    launch(&copy, &module, &source, &mut weight, 2_000_000, 3)?;
    let later;
    {
        use std::{
            future::{
                Future,
                poll_fn,
            },
            pin::pin,
            task::Poll,
        };
        let mut moving = pin!(weight.handoff_completed(&compute));
        assert!(clumsy_runtime::block_on(poll_fn(|cx| Poll::Ready(moving.as_mut().poll(cx)))).is_pending());
        launch(&copy, &module, &source, &mut scratch, 20_000_000, 7)?;
        later = copy.record_event()?;
        clumsy_runtime::block_on(moving)?;
    }
    assert_eq!(compute.clone_dtoh(&weight)?, [11 ^ expected(3, 2_000_000)]);
    assert!(
        !later.query()?,
        "completed handoff inherited unrelated future upload work"
    );
    copy.synchronize()?;
    weight.handoff(&copy)?;
    copy.memcpy_htod(&mut weight, &[999])?;
    // After handoff, dropping the original stream wrapper cannot invalidate work.
    weight.handoff(&compute)?;
    drop(copy);
    assert_eq!(compute.clone_dtoh(&weight)?, [999]);
    let survivor = weight.slice(0..1)?;
    drop(weight);
    assert_eq!(compute.clone_dtoh(&survivor)?, [999]);
    println!(
        "HANDOFF_PASS {}: exact reuse, alias/owner rejection, reverse overwrite dependency; pending handoff {handoff_us:.1} us",
        B::BACKEND.name()
    );
    Ok(())
}
#[cfg(feature = "cuda")]
fn cuda(
    stream: &Rc<Stream<clumsy_gpu_driver::Cuda>>,
    module: &Module<clumsy_gpu_driver::Cuda>,
    input: &Buffer<clumsy_gpu_driver::Cuda, u32>,
    out: &mut Buffer<clumsy_gpu_driver::Cuda, u32>,
    mut n: u32,
    mut seed: u32,
) -> Result<()> {
    let function = module.function(c"handoff_read")?;
    let (mut source, _read) = input.device_ptr(stream)?;
    let (mut dest, _write) = out.device_ptr_mut(stream)?;
    let mut args = [
        (&mut source as *mut u64).cast(),
        (&mut dest as *mut u64).cast(),
        (&mut n as *mut u32).cast(),
        (&mut seed as *mut u32).cast(),
    ];
    unsafe {
        clumsy_gpu_driver::cuda::check(stream.context().api().cuLaunchKernel(
            function,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            stream.raw(),
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        ))?;
    }
    Ok(())
}
#[cfg(feature = "hip")]
fn hip(
    stream: &Rc<Stream<clumsy_gpu_driver::Hip>>,
    module: &Module<clumsy_gpu_driver::Hip>,
    input: &Buffer<clumsy_gpu_driver::Hip, u32>,
    out: &mut Buffer<clumsy_gpu_driver::Hip, u32>,
    mut n: u32,
    mut seed: u32,
) -> Result<()> {
    let function = module.function(c"handoff_read")?;
    let (mut source, _read) = input.device_ptr(stream)?;
    let (mut dest, _write) = out.device_ptr_mut(stream)?;
    let mut args = [
        (&mut source as *mut u64).cast(),
        (&mut dest as *mut u64).cast(),
        (&mut n as *mut u32).cast(),
        (&mut seed as *mut u32).cast(),
    ];
    unsafe {
        clumsy_gpu_driver::hip::check(stream.context().api().hipModuleLaunchKernel(
            function,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            stream.raw(),
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        ))?;
    }
    Ok(())
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and the explicit handoff fixture"]
fn cuda_exclusive_stream_handoff() -> Result<()> {
    contract(
        &std::env::var("CLUMSY_HANDOFF_CUDA_IMAGE").expect("CUDA handoff image"),
        cuda,
    )
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP and the explicit handoff fixture"]
fn hip_exclusive_stream_handoff() -> Result<()> {
    contract(
        &std::env::var("CLUMSY_HANDOFF_HIP_IMAGE").expect("HIP handoff image"),
        hip,
    )
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA; records empty captures, never executes a graph"]
fn captured_source_or_destination_rejects_handoff() -> Result<()> {
    let owner = Device::<clumsy_gpu_driver::Cuda>::new(0)?;
    let source = owner.new_stream()?;
    let destination = owner.new_stream()?;
    let mut buffer = source.clone_htod(&[1u32])?;
    let mode = clumsy_gpu_driver::sys::cuda::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL;
    for capture in [&source, &destination] {
        capture.begin_capture(mode)?;
        let result = buffer.handoff(&destination);
        let graph = capture.end_capture()?;
        assert!(result.is_err());
        assert!(buffer.device_ptr(&source).is_ok());
        drop(graph);
    }
    buffer.handoff(&destination)?;
    assert_eq!(destination.clone_dtoh(&buffer)?, [1]);
    Ok(())
}
