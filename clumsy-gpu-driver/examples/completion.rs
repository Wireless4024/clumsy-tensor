//! Minimal standard-library executor. The native qualification fixture separately
//! proves pending GPU progress; this example verifies ordinary consumer ergonomics.
#[cfg(any(feature = "cuda", feature = "hip"))]
fn run<B: clumsy_gpu_driver::GpuBackend>() -> clumsy_gpu_driver::Result<()> {
    use clumsy_gpu_driver::Device;
    use std::{
        future::Future,
        pin::Pin,
        sync::Arc,
        task::{
            Context,
            Poll,
            Wake,
        },
    };
    struct WakeThread(std::thread::Thread);
    impl Wake for WakeThread {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let device = Device::<B>::new(0)?;
    let stream = device.new_stream()?;
    let buffer = stream.clone_htod(&[7u32, 11, 13])?;
    let mut completion = stream.completion()?.retain(buffer);
    let waker = std::task::Waker::from(Arc::new(WakeThread(std::thread::current())));
    let mut context = Context::from_waker(&waker);
    let buffer = loop {
        match Pin::new(&mut completion).poll(&mut context) {
            Poll::Ready(result) => break result?,
            Poll::Pending => std::thread::park(),
        }
    };
    assert_eq!(stream.clone_dtoh(&buffer)?, [7, 11, 13]);
    println!(
        "{} completion returned its retained buffer; completion mode={:?}",
        B::BACKEND.name(),
        device.completion_mode()
    );
    Ok(())
}
fn main() -> clumsy_gpu_driver::Result<()> {
    match std::env::args().nth(1).as_deref() {
        #[cfg(feature = "cuda")]
        Some("cuda") => run::<clumsy_gpu_driver::Cuda>(),
        #[cfg(feature = "hip")]
        Some("hip") => run::<clumsy_gpu_driver::Hip>(),
        _ => Err(clumsy_gpu_driver::Error::Invalid(
            "select cuda or hip and enable its feature",
        )),
    }
}
