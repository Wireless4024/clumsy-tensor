//! The device clock against the host's: the CPU owner reads zero, each GPU
//! owner's advances with wall time when one is present.
use clumsy_misc::Device;
use clumsy_misc::clock::read_clock;

// Two reads around a host pause: the device sees at least the pause and at
// most the host's whole span, with a tenth of slack for the clocks' rates.
#[cfg(any(feature = "cuda", feature = "hip"))]
fn check(device: &Device) {
    use std::time::{
        Duration,
        Instant,
    };
    let pause = Duration::from_millis(200);
    let started = Instant::now();
    let first = read_clock(device).unwrap();
    std::thread::sleep(pause);
    let second = read_clock(device).unwrap();
    let span = started.elapsed();
    let seen = Duration::from_nanos(second.wrapping_sub(first));
    assert!(
        seen >= pause * 9 / 10 && seen <= span * 11 / 10,
        "the device saw {seen:?} of a {pause:?} pause within {span:?}"
    );
}

#[test]
fn cpu_owner_reads_zero() {
    assert_eq!(read_clock(&Device::Cpu).unwrap(), 0);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device; run explicitly with --ignored"]
fn cuda_owner_clock_keeps_wall_time() {
    check(&Device::cuda(0).unwrap());
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires a HIP device and a published misc image; run explicitly with --ignored"]
fn hip_owner_clock_keeps_wall_time() {
    check(&Device::hip(0).unwrap());
}
