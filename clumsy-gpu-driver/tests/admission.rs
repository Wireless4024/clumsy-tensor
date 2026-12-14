#![cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_gpu_driver::{
    Device,
    Error,
};
use std::{
    fs::File,
    io::{
        BufRead,
        BufReader,
    },
    process::{
        Command,
        Stdio,
    },
    time::Duration,
};

// Exercise the public constructor in a fresh process. A missing explicit library
// distinguishes admission from native initialization without touching hardware.
#[test]
fn process_admission_precedes_driver_loading() {
    const TEST: &str = "process_admission_precedes_driver_loading";
    const PROBE: &str = "CLUMSY_TEST_ADMISSION_BACKEND";
    if let Ok(backend) = std::env::var(PROBE) {
        eprintln!("opening");
        let result = match backend.as_str() {
            #[cfg(feature = "cuda")]
            "cuda" => Device::<clumsy_gpu_driver::Cuda>::new(0).unwrap_err(),
            #[cfg(feature = "hip")]
            "hip" => Device::<clumsy_gpu_driver::Hip>::new(0).unwrap_err(),
            _ => unreachable!(),
        };
        if std::env::var("CLUMSY_DEVICE_LOCK").unwrap() == "fail" {
            assert!(
                matches!(result, Error::DeviceLock(_)) && result.to_string().contains("reserved"),
                "{result}"
            );
        } else {
            assert!(matches!(result, Error::Load(_)), "{result}");
        }
        return;
    }
    for (backend, library) in [
        #[cfg(feature = "cuda")]
        ("cuda", "CLUMSY_CUDA_LIBRARY"),
        #[cfg(feature = "hip")]
        ("hip", "CLUMSY_HIP_LIBRARY"),
    ] {
        let path = std::env::temp_dir().join(format!("clumsy-lock-{backend}-{}", std::process::id()));
        let holder = File::create_new(&path).unwrap();
        holder.lock().unwrap();
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args(["--exact", TEST, "--nocapture"])
            .env(PROBE, backend)
            .env(library, path.with_extension("missing"))
            .env("CLUMSY_DEVICE_LOCK_PATH", &path);
        // Fail fast or explicitly bypass the held lock.
        for mode in ["fail", "off"] {
            assert!(command.env("CLUMSY_DEVICE_LOCK", mode).status().unwrap().success());
        }
        let mut child = command
            .env("CLUMSY_DEVICE_LOCK", "wait")
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut ready = String::new();
        let mut stderr = BufReader::new(child.stderr.take().unwrap());
        stderr.read_line(&mut ready).unwrap();
        assert_eq!(ready.trim(), "opening");
        std::thread::sleep(Duration::from_millis(200));
        assert!(child.try_wait().unwrap().is_none(), "constructor did not wait");
        drop(holder);
        assert!(child.wait().unwrap().success());
        std::fs::remove_file(path).unwrap();
    }
}
