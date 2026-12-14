//! Host wall time for ordinary GPU events, with manual reuse as a control.
#[cfg(any(feature = "cuda", feature = "hip"))]
fn measure<B: clumsy_gpu_driver::GpuBackend>() -> clumsy_gpu_driver::Result<()> {
    use clumsy_gpu_driver::{
        Device,
        TransferPool,
    };
    use std::time::Instant;
    const N: usize = 4096;
    let device = Device::<B>::new(0)?;
    let stream = device.new_stream()?;
    let mut retained = device.new_event(false)?;
    let pool = TransferPool::new(stream.clone(), 4096, 1)?;
    let dst = stream.clone_htod(&[0u8; 4096])?;
    let cases = [
        "new_drop",
        "record_sync_drop",
        "rerecord_sync",
        "completion_wait",
        "upload_4k_wait",
        "completion_batch_32",
    ];
    println!("backend,round,case,ns_per_event");
    for round in 0..=12 {
        for i in 0..cases.len() {
            let case = cases[(i + round) % cases.len()];
            stream.synchronize()?;
            let start = Instant::now();
            if case == "completion_batch_32" {
                let mut batch = Vec::with_capacity(32);
                for _ in 0..N / 32 {
                    for _ in 0..32 {
                        batch.push(stream.completion()?);
                    }
                    for fence in batch.drain(..) {
                        fence.wait()?;
                    }
                }
            } else {
                for _ in 0..N {
                    match case {
                        "new_drop" => drop(device.new_event(false)?),
                        "record_sync_drop" => stream.record_event()?.synchronize()?,
                        "rerecord_sync" => {
                            retained.record(&stream)?;
                            retained.synchronize()?;
                        }
                        "completion_wait" => stream.completion()?.wait()?,
                        "upload_4k_wait" => {
                            drop(pool.upload(pool.acquire(4096)?, dst.slice(0..4096)?)?.wait()?);
                        }
                        _ => unreachable!(),
                    }
                }
            }
            let ns = start.elapsed().as_nanos() as f64 / N as f64;
            device.check_err()?;
            if round != 0 {
                println!("{},{round},{case},{ns:.1}", B::BACKEND.name());
            }
        }
    }
    Ok(())
}
fn main() -> clumsy_gpu_driver::Result<()> {
    match std::env::args().nth(1).as_deref() {
        #[cfg(feature = "cuda")]
        Some("cuda") => measure::<clumsy_gpu_driver::Cuda>(),
        #[cfg(feature = "hip")]
        Some("hip") => measure::<clumsy_gpu_driver::Hip>(),
        _ => Err(clumsy_gpu_driver::Error::Invalid("select cuda or hip")),
    }
}
