//! Print one `DEVICE` line for each native device of the enabled backends, with
//! the kernel-image target and the integrated flag its driver reports. A
//! backend whose driver loads and reports no device prints `NO_DEVICE`. One
//! whose driver cannot list devices prints `DRIVER_UNAVAILABLE` with the
//! error on one line. `cargo xtask test` reads these lines to choose a card.
//! For example: `--features cuda,hip --example devices`.
#[cfg(any(feature = "cuda", feature = "hip"))]
fn report(backend: &str, devices: Result<Vec<clumsy_gpu_driver::DeviceInfo<usize>>, clumsy_gpu_driver::Error>) {
    match devices {
        Ok(devices) if !devices.is_empty() => {
            for device in devices {
                println!(
                    "DEVICE backend={backend} ordinal={} target={} integrated={} name={}",
                    device.selector,
                    device.target.as_deref().unwrap_or(""),
                    device.integrated,
                    device.name
                );
            }
        }
        Ok(_) => println!("NO_DEVICE backend={backend}"),
        Err(error) if error.kind() == clumsy_gpu_driver::ErrorKind::NoDevice => println!("NO_DEVICE backend={backend}"),
        Err(error) => {
            let error = error.to_string();
            let lines: Vec<_> = error.lines().map(str::trim).filter(|line| !line.is_empty()).collect();
            println!("DRIVER_UNAVAILABLE backend={backend} error={}", lines.join(" "));
        }
    }
}
fn main() {
    #[cfg(feature = "cuda")]
    report(
        clumsy_compute::launch::Backend::Cuda.key(),
        clumsy_gpu_driver::Device::<clumsy_gpu_driver::Cuda>::list(),
    );
    #[cfg(feature = "hip")]
    report(
        clumsy_compute::launch::Backend::Hip.key(),
        clumsy_gpu_driver::Device::<clumsy_gpu_driver::Hip>::list(),
    );
}
