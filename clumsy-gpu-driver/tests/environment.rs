// The same source is also included by build.rs; these tests need no native SDK.
#[allow(dead_code)]
#[path = "../src/environment.rs"]
mod environment;

#[cfg(any(feature = "cuda", feature = "hip"))]
#[test]
fn visibility_child() {
    if std::env::var_os("CLUMSY_TEST_VISIBILITY_CHILD").is_none() {
        return;
    }
    fn count<B: clumsy_gpu_driver::GpuBackend>() {
        match clumsy_gpu_driver::Device::<B>::list() {
            Ok(devices) => println!("VISIBLE {} {}", B::BACKEND.name(), devices.len()),
            // Other errors are not hidden.
            Err(error) if error.kind() == clumsy_gpu_driver::ErrorKind::NoDevice => {
                println!("VISIBLE {} 0", B::BACKEND.name())
            }
            Err(error) => panic!("{} discovery: {error}", B::BACKEND.name()),
        }
    }
    #[cfg(feature = "cuda")]
    count::<clumsy_gpu_driver::Cuda>();
    #[cfg(feature = "hip")]
    count::<clumsy_gpu_driver::Hip>();
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[test]
#[ignore = "requires working CUDA and HIP devices; select the AMD device through ROCR_VISIBLE_DEVICES"]
fn native_masks_remain_independent_in_a_mixed_backend_process() {
    use std::process::Command;
    for (cuda, hip, expected) in [
        ("-1", "0", ["VISIBLE CUDA 0", "VISIBLE HIP 1"]),
        ("0", "-1", ["VISIBLE CUDA 1", "VISIBLE HIP 0"]),
    ] {
        let result = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "visibility_child", "--nocapture"])
            .env("CLUMSY_TEST_VISIBILITY_CHILD", "1")
            .env("CUDA_VISIBLE_DEVICES", cuda)
            .env("HIP_VISIBLE_DEVICES", hip)
            .output()
            .unwrap();
        assert!(result.status.success(), "{result:?}");
        let text = clumsy_simd::utf8::from_utf8_lossy(&result.stdout);
        for message in expected {
            assert!(text.contains(message), "{text}");
        }
        println!("NATIVE_VISIBILITY_PASS CUDA_VISIBLE_DEVICES={cuda} HIP_VISIBLE_DEVICES={hip}");
    }
}
