//! Read adjacent weight ranges using the device's completion policy and fixed buffers.
//! Verification downloads are outside the read/upload lifetime, into one reused buffer.
use clumsy_runtime::{
    fs::{
        File,
        FixedIo,
        ReadRequest,
        RegisteredBuffers,
    },
    run,
};
use std::{
    error::Error,
    path::PathBuf,
};
type Result<T> = std::result::Result<T, Box<dyn Error>>;
struct Config {
    path: PathBuf,
    bytes: usize,
    count: usize,
    slots: usize,
}
fn cpu(c: &Config) -> Result<()> {
    run(async {
        let file = File::open(&c.path).await?;
        let pool = clumsy_runtime::buf::ReadBuffers::new(c.bytes, 1)?;
        let registered = RegisteredBuffers::new(pool.allocations());
        for i in 0..c.count {
            let read = ReadRequest::new(i, file.clone(), (i * c.bytes) as u64, pool.acquire(c.bytes)?)
                .registered(&registered, FixedIo::Prefer)
                .read()
                .await;
            read.result?;
        }
        println!(
            "file I/O: {:?}; registration: {:?}",
            registered.io_stats(),
            registered.unavailable_reason()
        );
        Ok::<_, Box<dyn Error>>(())
    })?;
    println!("Read {} ranges with one reusable CPU buffer", c.count);
    Ok(())
}
#[cfg(any(feature = "cuda", feature = "hip"))]
fn gpu<B: clumsy_gpu_driver::GpuBackend>(c: &Config) -> Result<()> {
    use clumsy_gpu_driver::{
        Device,
        TransferPool,
    };
    let device = Device::<B>::new(0)?;
    let stream = device.new_stream()?;
    let output = unsafe { stream.alloc::<u8>(c.bytes.checked_mul(c.count).ok_or("device extent overflow")?)? };
    let pool = TransferPool::new(stream.clone(), c.bytes, c.slots)?;
    let mut verify = vec![0u8; c.bytes];
    {
        use futures_util::stream::{
            FuturesUnordered,
            StreamExt,
        };
        run(async {
            let file = File::open(&c.path).await?;
            let registered = RegisteredBuffers::new(pool.allocations());
            let mut jobs = FuturesUnordered::new();
            let mut next = 0;
            loop {
                while next < c.count && jobs.len() < c.slots {
                    let (file, pool, index) = (file.clone(), pool.clone(), next);
                    let registration = registered.clone();
                    next += 1;
                    let host = pool.acquire(c.bytes)?;
                    let view = output.slice(index * c.bytes..(index + 1) * c.bytes)?;
                    let offset = (index * c.bytes) as u64;
                    jobs.push(clumsy_runtime::spawn(async move {
                        let read = ReadRequest::new(index, file, offset, host)
                            .registered(&registration, FixedIo::Prefer)
                            .read()
                            .await;
                        read.result?;
                        Ok::<_, Box<dyn Error>>(pool.upload(read.buffer, view)?.await?)
                    }));
                }
                let Some(result) = jobs.next().await else {
                    break;
                };
                let (host, view) = result??;
                stream.memcpy_dtoh(&view, &mut verify)?;
                assert_eq!(host.as_bytes(), verify.as_slice());
            }
            println!(
                "file I/O: {:?}; registration: {:?}",
                registered.io_stats(),
                registered.unavailable_reason()
            );
            Ok::<_, Box<dyn Error>>(())
        })?;
    }
    assert_eq!(pool.stats().checked_out, 0);
    println!(
        "{}: verified {} read/upload jobs using {} fixed host slots and one final device allocation",
        B::BACKEND.name(),
        c.count,
        c.slots
    );
    Ok(())
}
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let device = args
        .next()
        .ok_or("usage: owned_pipeline <cpu|cuda|hip> <file> <weight-bytes> <weights> <slots>")?;
    let c = Config {
        path: args.next().ok_or("missing file")?.into(),
        bytes: args.next().ok_or("missing weight bytes")?.parse()?,
        count: args.next().ok_or("missing weight count")?.parse()?,
        slots: args.next().ok_or("missing slot count")?.parse()?,
    };
    if args.next().is_some()
        || c.bytes == 0
        || c.count == 0
        || c.slots == 0
        || c.slots > 1024
        || c.bytes.checked_mul(c.count).is_none()
    {
        return Err("invalid extent or slot count".into());
    }
    match device.as_str() {
        "cpu" => cpu(&c),
        #[cfg(feature = "cuda")]
        "cuda" => gpu::<clumsy_gpu_driver::Cuda>(&c),
        #[cfg(feature = "hip")]
        "hip" => gpu::<clumsy_gpu_driver::Hip>(&c),
        _ => Err("requested backend is not built".into()),
    }
}
