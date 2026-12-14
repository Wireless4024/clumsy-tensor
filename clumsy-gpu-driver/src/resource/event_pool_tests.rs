use super::*;

fn device_event_lifetimes<B: GpuBackend>() -> Result<()>
where
    B::RawEvent: PartialEq,
{
    let device = Device::<B>::new(0)?;
    let stream = device.new_stream()?;
    let other = device.new_stream()?;
    let depth = || device.idle_events.borrow().len();

    let held = stream.record_event()?;
    let raw = held.raw;
    held.synchronize()?;
    let concurrent = other.record_event()?;
    assert_ne!(concurrent.raw, raw, "the caller still owns its completed event");
    drop(concurrent);
    assert_eq!(depth(), 0);
    drop(held);
    assert_eq!(depth(), 1);
    let reused = other.record_event()?;
    assert_eq!(reused.raw, raw);
    assert_eq!(depth(), 0);
    drop(reused);
    assert_eq!(depth(), 0, "no observed completion; destroy instead of reusing");

    let fence = stream.record_event()?;
    other.wait_event(&fence)?;
    fence.synchronize()?;
    drop(fence);
    assert_eq!(depth(), 0, "a GPU-side waiter owns the dependency");

    let burst = (0..=IDLE_EVENT_LIMIT)
        .map(|i| if i % 2 == 0 { &stream } else { &other }.record_event())
        .collect::<Result<Vec<_>>>()?;
    stream.synchronize()?;
    other.synchronize()?;
    for fence in burst {
        assert!(fence.query()?);
    }
    assert_eq!(depth(), IDLE_EVENT_LIMIT);
    drop(stream);
    drop(other);
    assert_eq!(
        depth(),
        IDLE_EVENT_LIMIT,
        "dropping streams does not drain the device cache"
    );
    let next = device.default_stream().record_event()?;
    assert_eq!(depth(), IDLE_EVENT_LIMIT - 1);
    next.synchronize()?;
    drop(next);
    device.check_err()
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn cuda_device_event_lifetimes() -> Result<()> {
    device_event_lifetimes::<crate::Cuda>()
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires a HIP device"]
fn hip_device_event_lifetimes() -> Result<()> {
    device_event_lifetimes::<crate::Hip>()
}
