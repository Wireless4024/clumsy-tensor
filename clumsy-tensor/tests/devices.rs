use clumsy_tensor::{
    Device,
    DeviceSelector,
};
use std::process::{
    Command,
    Output,
};

#[test]
fn selectors_are_typed_and_strict() {
    for (text, selector) in [
        ("cpu", DeviceSelector::Cpu),
        ("cuda", DeviceSelector::Cuda(0)),
        ("cuda(12)", DeviceSelector::Cuda(12)),
        ("cuda:0", DeviceSelector::Cuda(0)),
        (" cuda:12 ", DeviceSelector::Cuda(12)),
        ("hip", DeviceSelector::Hip(0)),
        ("hip(3)", DeviceSelector::Hip(3)),
        ("hip:0", DeviceSelector::Hip(0)),
        ("hip:3", DeviceSelector::Hip(3)),
    ] {
        assert_eq!(text.parse::<DeviceSelector>().unwrap(), selector);
        assert_eq!(selector.to_string().parse::<DeviceSelector>().unwrap(), selector);
    }
    for text in [
        "",
        "gpu",
        "CPU",
        "cpu(0)",
        "cpu:0",
        "cuda:",
        "cuda: 1",
        "cuda:(0)",
        "hip:1:2",
        "hip:-1",
        "hip:+1",
        "cuda:99999999999999999999999999999999999999999",
        "cuda()",
        "cuda(-1)",
        "hip(+1)",
        "cuda(1x)",
        "cuda(1))",
        "cuda(0)(1)",
        "hip(1",
        "cuda(99999999999999999999999999999999999999999)",
    ] {
        assert!(text.parse::<DeviceSelector>().is_err(), "{text}");
    }
    assert_eq!("cpu".parse::<Device>().unwrap(), Device::Cpu);
}
#[test]
fn discovery_retains_cpu() {
    let listing = Device::list();
    assert_eq!(listing.devices[0].selector, DeviceSelector::Cpu);
    assert!(listing.to_string().contains("cpu\tCPU"));
    #[cfg(not(any(feature = "cuda", feature = "hip")))]
    {
        assert_eq!(listing.devices.len(), 1);
        assert!(listing.unavailable.is_empty());
    }
}
#[test]
fn cpu_memory_query_is_explicitly_unavailable() {
    assert!(Device::Cpu.memory_info().unwrap().is_none());
}
#[test]
#[ignore = "requires an explicitly selected native CUDA/HIP device"]
fn native_memory_query_has_sensible_bounds() {
    let device = Device::from_env().unwrap();
    let memory = device.memory_info().unwrap().expect("native memory query");
    assert!(memory.total_bytes > 0);
    assert!(memory.free_bytes <= memory.total_bytes);
}
// Exercise the real startup exit in a child process; never mutate this
// multi-threaded test process's environment.
#[test]
fn environment_child() {
    let Some(mode) = std::env::var_os("CLUMSY_TEST_DEVICE_CHILD") else {
        return;
    };
    if mode == "armed" {
        clumsy_tensor::transfer::set_auto_transfer(true);
    }
    match Device::from_env() {
        Ok(device) => {
            println!("SELECTED {device:?}");
            println!("AUTO_TRANSFER {}", clumsy_tensor::transfer::auto_transfer_enabled());
            #[cfg(feature = "dynamic")]
            println!("PROVIDER_COUNTS {:?}", clumsy_backend_example::diagnostics::counts());
        }
        Err(error) => {
            eprintln!("SELECTION_ERROR {error:#}");
            std::process::exit(23);
        }
    }
}
fn child(selector: Option<&str>, variable: Option<(&str, &str)>) -> Output {
    child_in("1", selector, variable)
}
/// `mode` "armed" permits automatic transfers before the child selects its device.
fn child_in(mode: &str, selector: Option<&str>, variable: Option<(&str, &str)>) -> Output {
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args(["--exact", "environment_child", "--nocapture"])
        .env("CLUMSY_TEST_DEVICE_CHILD", mode)
        .env_remove("CLUMSY_DEVICE")
        .env_remove("CLUMSY_DEVICE_LIST")
        .env_remove("CLUMSY_AUTO_TRANSFER")
        .env_remove("CLUMSY_KERNEL_IMAGES");
    if let Some(selector) = selector {
        command.env("CLUMSY_DEVICE", selector);
    }
    if let Some((name, value)) = variable {
        command.env(name, value);
    }
    command.output().unwrap()
}
#[test]
fn environment_selection_and_listing_exit() {
    for selector in [None, Some("cpu")] {
        let output = child(selector, None);
        assert!(output.status.success(), "{output:?}");
        assert!(clumsy_simd::utf8::from_utf8_lossy(&output.stdout).contains("SELECTED Cpu"));
    }
    let invalid = child(Some("cuda(-1)"), None);
    assert_eq!(invalid.status.code(), Some(23));
    assert!(clumsy_simd::utf8::from_utf8_lossy(&invalid.stderr).contains("nonnegative decimal"));
    let output = child(Some("invalid-before-list"), Some(("CLUMSY_DEVICE_LIST", "1")));
    assert!(output.status.success(), "{output:?}");
    let printed = clumsy_simd::utf8::from_utf8_lossy(&output.stdout);
    assert!(printed.contains("Available clumsy devices:"));
    assert!(printed.contains("cpu\tCPU"));
    assert!(!printed.contains("SELECTED"));
    for (enabled, selector) in [(cfg!(feature = "cuda"), "cuda"), (cfg!(feature = "hip"), "hip")] {
        if !enabled {
            let output = child(Some(selector), None);
            assert_eq!(output.status.code(), Some(23));
            assert!(clumsy_simd::utf8::from_utf8_lossy(&output.stderr).contains("backend is disabled"));
        }
    }
}
#[test]
fn environment_fallback_is_explicit_and_reports_every_failure() {
    for selector in ["cpu;cuda(2147483648)", "cuda(2147483648);hip(2147483648);cpu"] {
        let output = child(Some(selector), None);
        assert!(output.status.success(), "{output:?}");
        assert!(clumsy_simd::utf8::from_utf8_lossy(&output.stdout).contains("SELECTED Cpu"));
    }
    let output = child(Some("cuda(2147483648);hip(2147483648)"), None);
    assert_eq!(output.status.code(), Some(23));
    let error = clumsy_simd::utf8::from_utf8_lossy(&output.stderr);
    assert!(error.contains("no requested device could be opened"), "{error}");
    for (selector, enabled, backend) in [
        ("cuda(2147483648)", cfg!(feature = "cuda"), "CUDA"),
        ("hip(2147483648)", cfg!(feature = "hip"), "HIP"),
    ] {
        assert!(error.contains(selector), "{error}");
        if !enabled {
            assert!(error.contains(&format!("{backend} backend is disabled")), "{error}");
        }
    }
    assert!(error.find("cuda(2147483648)") < error.find("hip(2147483648)"));
    let empty = child(Some(" ; "), None);
    assert_eq!(empty.status.code(), Some(23));
    assert!(
        "cpu;cpu".parse::<Device>().is_err(),
        "ordinary parsing stays single-device"
    );
}

#[test]
#[cfg(feature = "dynamic")]
fn environment_fallback_opens_only_through_the_first_success() {
    for (selector, initializations, cpu) in [
        ("example-dynamic;example-dynamic", 1, false),
        ("example-dynamic();example-dynamic()", 1, false),
        ("example-dynamic(adapter=99);example-dynamic;example-dynamic", 2, false),
        ("cpu;example-dynamic", 0, true),
        ("example-dynamic(adapter=99);cpu;example-dynamic", 1, true),
        ("example-dynamic(opaque=(a;b), tail=c);cpu", 1, true),
    ] {
        let output = child(Some(selector), None);
        assert!(output.status.success(), "{selector}: {output:?}");
        let printed = clumsy_simd::utf8::from_utf8_lossy(&output.stdout);
        assert!(
            printed.contains(&format!("initializations: {initializations},")),
            "{printed}"
        );
        assert_eq!(printed.contains("SELECTED Cpu"), cpu, "{printed}");
        if initializations == 0 {
            assert!(printed.contains("factories: 0,"), "{printed}");
        }
    }
    let output = child(
        Some("example-dynamic(opaque=(a;b), tail=c);example-dynamic(adapter=99)"),
        None,
    );
    let error = clumsy_simd::utf8::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(23));
    assert!(
        error.contains("unrecognized example arguments: \"opaque=(a;b), tail=c\""),
        "{error}"
    );
    assert!(
        error.contains("unrecognized example arguments: \"adapter=99\""),
        "{error}"
    );
}

#[test]
#[cfg(feature = "dynamic")]
fn environment_keeps_unbalanced_provider_arguments_opaque() {
    for selector in [
        "example-dynamic();cpu(0))",
        "example-dynamic(opaque=);tail=x)",
        "example-dynamic(opaque=(;tail=x)",
        "example-dynamic(quoted=\")\";tail=x)",
        "example-dynamic();cpu)(",
    ] {
        let expected = format!("{:#}", selector.parse::<Device>().unwrap_err());
        let output = child(Some(selector), None);
        assert_eq!(output.status.code(), Some(23), "{selector}: {output:?}");
        let error = clumsy_simd::utf8::from_utf8_lossy(&output.stderr);
        assert!(error.contains(&expected), "{selector}: {error}; expected {expected}");
        assert!(!error.contains("no requested device could be opened"), "{error}");
    }
}

#[test]
fn environment_arms_auto_transfer_only_on_an_exact_one() {
    for (value, armed) in [(None, false), (Some("0"), false), (Some("1"), true)] {
        let output = child(Some("cpu"), value.map(|value| ("CLUMSY_AUTO_TRANSFER", value)));
        assert!(output.status.success(), "{output:?}");
        let printed = clumsy_simd::utf8::from_utf8_lossy(&output.stdout);
        assert!(printed.contains(&format!("AUTO_TRANSFER {armed}")), "{printed}");
    }
    // Zero and an unset variable leave a permission the program already set.
    for value in [None, Some("0")] {
        let output = child_in("armed", Some("cpu"), value.map(|value| ("CLUMSY_AUTO_TRANSFER", value)));
        assert!(output.status.success(), "{output:?}");
        let printed = clumsy_simd::utf8::from_utf8_lossy(&output.stdout);
        assert!(printed.contains("AUTO_TRANSFER true"), "{printed}");
    }
    for value in ["", "true", "01", " 1"] {
        let invalid = child(Some("cpu"), Some(("CLUMSY_AUTO_TRANSFER", value)));
        assert_eq!(invalid.status.code(), Some(23), "{value:?}");
        assert!(clumsy_simd::utf8::from_utf8_lossy(&invalid.stderr).contains("expected 0 or 1"));
    }
}
