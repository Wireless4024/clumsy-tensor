use clumsy_gpu_driver::{
    DeviceInfo,
    DeviceListing,
};

#[test]
fn external_selectors_reuse_listing_without_native_features() {
    // Neither Default nor Display is required merely to collect selections.
    #[derive(Debug, PartialEq, Eq)]
    enum External {
        Cpu,
        Accelerator(usize),
    }
    let mut listing = DeviceListing::<External>::default();
    listing.devices.push(DeviceInfo {
        selector: External::Cpu,
        name: "CPU".into(),
        target: None,
        total_memory_bytes: None,
        sensor: None,
        integrated: false,
    });
    assert_eq!(
        DeviceInfo {
            selector: 0usize,
            name: "discrete".into(),
            target: Some("sm_89".into()),
            total_memory_bytes: Some(16 << 30),
            sensor: None,
            integrated: false,
        }
        .to_string(),
        "0\tdiscrete\tsm_89"
    );
    let info = DeviceInfo {
        selector: 2usize,
        name: "external accelerator".into(),
        target: Some("gfx1036".into()),
        total_memory_bytes: Some(8 << 30),
        sensor: None,
        integrated: true,
    };
    assert_eq!(info.to_string(), "2\texternal accelerator\tgfx1036\tintegrated");
    listing.append::<&str>("external", Ok(vec![info.map_selector(External::Accelerator)]));
    listing.append::<&str>("hip", Err("driver unavailable"));
    listing.append::<&str>("empty", Ok(vec![]));
    assert_eq!(listing.devices.len(), 2);
    assert_eq!(listing.devices[1].selector, External::Accelerator(2));
    assert_eq!(listing.devices[1].name, "external accelerator");
    assert_eq!(listing.devices[1].target.as_deref(), Some("gfx1036"));
    assert_eq!(listing.devices[1].total_memory_bytes, Some(8 << 30));
    assert!(listing.devices[1].integrated);
    assert_eq!(listing.unavailable, [("hip", "driver unavailable".into())]);
}
#[cfg(any(feature = "cuda", feature = "hip"))]
fn sample_devices(devices: &[DeviceInfo<usize>]) {
    for device in devices {
        if let Some(sensor) = &device.sensor {
            let sample = sensor.sample();
            println!("{sensor:?}: {sample:?}");
            assert!(sample.utilization_percent.is_none_or(|busy| busy <= 100));
            if let (Some(used), Some(total)) = (sample.used_bytes, sample.total_bytes) {
                assert!(used <= total);
            }
        }
    }
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an installed CUDA driver"]
fn cuda_discovery() {
    let devices = clumsy_gpu_driver::Device::<clumsy_gpu_driver::Cuda>::list().unwrap();
    assert!(!devices.is_empty());
    assert_eq!(devices[0].selector, 0);
    assert!(!devices[0].name.is_empty());
    assert!(
        devices
            .iter()
            .all(|device| device.target.as_deref().is_some_and(|target| target.starts_with("sm_")))
    );
    println!("CUDA_DISCOVERY {devices:?}");
    sample_devices(&devices);
    assert!(
        devices
            .iter()
            .all(|device| device.total_memory_bytes.is_some_and(|bytes| bytes > 0))
    );
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires an installed HIP driver"]
fn hip_discovery() {
    let devices = clumsy_gpu_driver::Device::<clumsy_gpu_driver::Hip>::list().unwrap();
    assert!(!devices.is_empty());
    assert_eq!(devices[0].selector, 0);
    assert!(!devices[0].name.is_empty());
    assert!(
        devices
            .iter()
            .all(|device| device.target.as_deref().is_some_and(|target| target.starts_with("gfx")))
    );
    println!("HIP_DISCOVERY {devices:?}");
    sample_devices(&devices);
    assert!(
        devices
            .iter()
            .all(|device| device.total_memory_bytes.is_some_and(|bytes| bytes > 0))
    );
}
