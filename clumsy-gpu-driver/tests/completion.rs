#![cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_gpu_driver::{
    Buffer,
    CompletionMode,
    Device,
    Error,
    GpuBackend,
    Module,
    Result,
    Stream,
};
use std::{
    cell::Cell,
    future::Future,
    pin::Pin,
    rc::Rc,
    sync::{
        Arc,
        atomic::{
            AtomicBool,
            AtomicUsize,
            Ordering,
        },
    },
    task::{
        Context,
        Poll,
        Wake,
    },
    time::{
        Duration,
        Instant,
    },
};

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn clumsy_completion_phase(phase: u32) {
    std::hint::black_box(phase);
}
struct Signal {
    thread: std::thread::Thread,
    notified: AtomicBool,
    wakes: AtomicUsize,
}
impl Wake for Signal {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.wakes.fetch_add(1, Ordering::SeqCst);
        self.notified.store(true, Ordering::Release);
        self.thread.unpark();
    }
}
fn drive<T>(
    completion: &mut (impl Future<Output = Result<T>> + Unpin),
    mode: CompletionMode,
) -> Result<(T, usize, usize)> {
    let signal = Arc::new(Signal {
        thread: std::thread::current(),
        notified: AtomicBool::new(false),
        wakes: AtomicUsize::new(0),
    });
    let waker = std::task::Waker::from(signal.clone());
    let mut cx = Context::from_waker(&waker);
    let mut pending = 0;
    let other_progress = Cell::new(0usize);
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match Pin::new(&mut *completion).poll(&mut cx) {
            Poll::Ready(value) => {
                if mode == CompletionMode::Blocking {
                    assert_eq!(pending, 0);
                } else {
                    assert!(
                        pending > 0 && other_progress.get() > 0,
                        "must test a genuinely pending event"
                    );
                }
                return Ok((value?, pending, signal.wakes.load(Ordering::SeqCst)));
            }
            Poll::Pending => {
                pending += 1;
                // A distinct local task runs on the same executor thread while
                // the device future is pending; no polling timeout makes it ready.
                let independent = async {
                    other_progress.set(other_progress.get() + 1);
                };
                assert!(std::pin::pin!(independent).poll(&mut cx).is_ready());
                while !signal.notified.swap(false, Ordering::AcqRel) {
                    assert!(Instant::now() < deadline, "completion failed to wake executor");
                    std::thread::park_timeout(Duration::from_millis(100));
                }
            }
        }
    }
}
fn expected(mut value: u32, iterations: u32) -> u32 {
    for _ in 0..iterations {
        value ^= value << 13;
        value ^= value >> 17;
        value ^= value << 5;
    }
    value
}
type Launch<B> = fn(&Rc<Stream<B>>, &Module<B>, &mut Buffer<B, u32>, u32, u32) -> Result<()>;
fn contract<B: GpuBackend>(image: &str, launch: Launch<B>) -> Result<()> {
    let device = Device::<B>::new(0)?;
    let mode = device.completion_mode();
    let stream = device.new_stream()?;
    assert!(device.new_event(false)?.into_completion().is_err());
    let module = Rc::new(unsafe {
        Module::<B>::load(&device, std::fs::read(image).expect("read explicit completion fixture"))?
    });
    let mut first = unsafe { stream.alloc::<u32>(1)? };
    let mut later = unsafe { stream.alloc::<u32>(1)? };
    launch(&stream, &module, &mut first, 2_000_000, 7)?;
    let weak = Rc::downgrade(first.allocation());
    let mut completion = stream.completion()?.retain((first, module.clone()));
    launch(&stream, &module, &mut later, 40_000_000, 13)?;
    let tail = stream.record_event()?;
    clumsy_completion_phase(1);
    let ((first, retained_module), polls, wakes) = drive(&mut completion, mode)?;
    clumsy_completion_phase(2);
    assert!(
        !tail.query()?,
        "first fence must complete without draining later queued work"
    );
    drop(completion);
    drop(retained_module);
    assert_eq!(stream.clone_dtoh(&first)?, [expected(7, 2_000_000)]);
    assert_eq!(stream.clone_dtoh(&later)?, [expected(13, 40_000_000)]);
    // Drive the public ticket on the local runtime as well as the bare executor.
    let mut runtime = clumsy_runtime::Runtime::new().unwrap();
    launch(&stream, &module, &mut later, 64_000, 29)?;
    let later = runtime.block_on(stream.completion()?.retain(later))?;
    assert_eq!(stream.clone_dtoh(&later)?, [expected(29, 64_000)]);
    drop(first);
    assert!(weak.upgrade().is_none());
    println!(
        "COMPLETION_PASS {}: pending polls={polls}, wakeups={wakes}, independent task progressed={}, later work remained pending",
        B::BACKEND.name(),
        mode == CompletionMode::Cooperative
    );

    let mut dropped = unsafe { stream.alloc::<u32>(1)? };
    launch(&stream, &module, &mut dropped, 2_000_000, 17)?;
    let before = stream.record_event()?;
    let weak = Rc::downgrade(dropped.allocation());
    drop(stream.completion()?.retain(dropped));
    assert!(before.query()?);
    assert!(weak.upgrade().is_none());

    let mut failed = unsafe { stream.alloc::<u32>(1)? };
    launch(&stream, &module, &mut failed, 2_000_000, 19)?;
    let mut future = stream.completion()?.retain(failed);
    device.record_err::<()>(Err(Error::Invalid("recorded completion test error")));
    assert!(matches!(
        Pin::new(&mut future).poll(&mut Context::from_waker(std::task::Waker::noop())),
        Poll::Ready(Err(_))
    ));
    drop(future);
    stream.synchronize()?;

    let mut forgotten = unsafe { stream.alloc::<u32>(1)? };
    launch(&stream, &module, &mut forgotten, 2_000_000, 23)?;
    let weak = Rc::downgrade(forgotten.allocation());
    let future = stream.completion()?.retain((forgotten, module.clone()));
    std::mem::forget(future);
    stream.synchronize()?;
    assert!(weak.upgrade().is_some(), "forget must retain the owned payload");
    stream.completion()?.wait()?;
    println!(
        "COMPLETION_LIFETIME_PASS {}: drop drains, recorded error yields no payload, forget retains resources, explicit wait passes",
        B::BACKEND.name()
    );
    Ok(())
}
#[cfg(feature = "cuda")]
fn cuda_launch(
    stream: &Rc<Stream<clumsy_gpu_driver::Cuda>>,
    module: &Module<clumsy_gpu_driver::Cuda>,
    out: &mut Buffer<clumsy_gpu_driver::Cuda, u32>,
    mut iterations: u32,
    mut seed: u32,
) -> Result<()> {
    let function = module.function(c"completion_work")?;
    let (mut pointer, _guard) = out.device_ptr_mut(stream)?;
    let mut args = [
        (&mut pointer as *mut u64).cast(),
        (&mut iterations as *mut u32).cast(),
        (&mut seed as *mut u32).cast(),
    ];
    let code = unsafe {
        stream.context().api().cuLaunchKernel(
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
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(Error::Native {
            api: clumsy_gpu_driver::NativeApi::Driver(clumsy_compute::launch::Backend::Cuda),
            code,
        })
    }
}
#[cfg(feature = "hip")]
fn hip_launch(
    stream: &Rc<Stream<clumsy_gpu_driver::Hip>>,
    module: &Module<clumsy_gpu_driver::Hip>,
    out: &mut Buffer<clumsy_gpu_driver::Hip, u32>,
    mut iterations: u32,
    mut seed: u32,
) -> Result<()> {
    let function = module.function(c"completion_work")?;
    let (mut pointer, _guard) = out.device_ptr_mut(stream)?;
    let mut args = [
        (&mut pointer as *mut u64).cast(),
        (&mut iterations as *mut u32).cast(),
        (&mut seed as *mut u32).cast(),
    ];
    let code = unsafe {
        stream.context().api().hipModuleLaunchKernel(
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
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(Error::Native {
            api: clumsy_gpu_driver::NativeApi::Driver(clumsy_compute::launch::Backend::Hip),
            code,
        })
    }
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an explicitly built CUDA completion fixture"]
fn cuda_completion() -> Result<()> {
    contract(
        &std::env::var("CLUMSY_COMPLETION_CUDA_IMAGE").expect("CUDA fixture path"),
        cuda_launch,
    )
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires an explicitly built HIP completion fixture"]
fn hip_completion() -> Result<()> {
    contract(
        &std::env::var("CLUMSY_COMPLETION_HIP_IMAGE").expect("HIP fixture path"),
        hip_launch,
    )
}

#[path = "completion/download.rs"]
mod download;
#[path = "completion/owned.rs"]
mod owned;
#[path = "completion/ranges.rs"]
mod ranges;
#[cfg(all(feature = "cuda", feature = "hip"))]
#[path = "completion/shared.rs"]
mod shared;
#[cfg(feature = "cuda")]
#[path = "completion/upload.rs"]
mod upload;

#[cfg(all(clumsy_gpu_activity, feature = "cuda", feature = "hip"))]
#[path = "completion/gang.rs"]
mod gang;
#[cfg(feature = "fastrace")]
#[path = "completion/profiling.rs"]
mod profiling;

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[path = "completion/cost.rs"]
mod cost;
