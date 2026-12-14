#![cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_gpu_driver::Device;

// Seed a nondefault threshold so opt-out must preserve another caller's setting.
const INITIAL_THRESHOLD: u64 = 8 * 1024 * 1024;
fn verify_threshold(backend: &str, actual: u64) {
    let setting = std::env::var_os("CLUMSY_MEMPOOL_RETAIN");
    let expected = if setting.as_deref() == Some(std::ffi::OsStr::new("0")) {
        INITIAL_THRESHOLD
    } else {
        u64::MAX
    };
    assert_eq!(actual, expected);
    println!("MEMPOOL_RETAIN_PASS {backend} setting={setting:?} threshold={actual}");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA; run in a fresh process with CLUMSY_MEMPOOL_RETAIN unset, 0 or 1"]
fn cuda_mempool_retention() {
    use clumsy_gpu_driver::{
        Cuda,
        cuda::check,
        sys::cuda as sys,
    };
    let seed = Device::<Cuda>::new(0).unwrap();
    let api = seed.api();
    let mut ordinal = 0;
    let mut pool = std::ptr::null_mut();
    let mut threshold = INITIAL_THRESHOLD;
    let attribute = sys::CUmemPool_attribute_enum_CU_MEMPOOL_ATTR_RELEASE_THRESHOLD;
    unsafe {
        check(api.cuDeviceGet(&mut ordinal, 0)).unwrap();
        check(api.cuDeviceGetDefaultMemPool(&mut pool, ordinal)).unwrap();
        check(api.cuMemPoolSetAttribute(pool, attribute, (&mut threshold as *mut u64).cast())).unwrap();
    }
    let device = Device::<Cuda>::new(0).unwrap();
    assert!(device.capabilities().memory_pools);
    threshold = 0;
    unsafe {
        check(api.cuMemPoolGetAttribute(pool, attribute, (&mut threshold as *mut u64).cast())).unwrap();
    }
    verify_threshold("CUDA", threshold);
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP with default allocation policy; run in a fresh process with CLUMSY_MEMPOOL_RETAIN unset, 0 or 1"]
fn hip_mempool_retention() {
    use clumsy_gpu_driver::{
        AllocationKind,
        Hip,
        hip::check,
        sys::hip as sys,
    };
    let seed = Device::<Hip>::new(0).unwrap();
    let api = seed.api();
    let mut pool = std::ptr::null_mut();
    let mut threshold = INITIAL_THRESHOLD;
    let attribute = sys::hipMemPoolAttr_hipMemPoolAttrReleaseThreshold;
    unsafe {
        check(api.hipDeviceGetDefaultMemPool(&mut pool, 0)).unwrap();
        check(api.hipMemPoolSetAttribute(pool, attribute, (&mut threshold as *mut u64).cast())).unwrap();
    }
    let device = Device::<Hip>::new(0).unwrap();
    assert!(device.capabilities().memory_pools);
    assert_eq!(device.capabilities().allocation, AllocationKind::Synchronous);
    assert_eq!(device.allocation_pool_memory().unwrap(), None);
    threshold = 0;
    unsafe {
        check(api.hipMemPoolGetAttribute(pool, attribute, (&mut threshold as *mut u64).cast())).unwrap();
    }
    verify_threshold("HIP", threshold);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and CLUMSY_MEMPOOL_RETAIN=1; run in a fresh process"]
fn cuda_allocator_snapshot_tracks_live_and_reusable_backing() {
    use clumsy_gpu_driver::{
        AllocationKind,
        Cuda,
    };
    const BYTES: usize = 8 * 1024 * 1024;
    let device = Device::<Cuda>::new(0).unwrap();
    assert_eq!(device.capabilities().allocation, AllocationKind::StreamOrdered);
    let stream = device.new_stream().unwrap();
    let before = device.allocation_pool_memory().unwrap().unwrap();
    // SAFETY: this test never reads or launches work over the uninitialized bytes.
    let buffer = unsafe { stream.alloc::<u8>(BYTES) }.unwrap();
    stream.synchronize().unwrap();
    let live = device.allocation_pool_memory().unwrap().unwrap();
    assert!(live.used_bytes >= before.used_bytes + BYTES as u64);
    let alias = buffer.clone();
    drop(buffer);
    assert!(device.allocation_pool_memory().unwrap().unwrap().used_bytes >= live.used_bytes);
    drop(alias);
    stream.synchronize().unwrap();
    let idle = device.allocation_pool_memory().unwrap().unwrap();
    assert_eq!(idle.used_bytes, before.used_bytes);
    assert!(idle.reusable_bytes() >= BYTES as u64);
    let second = Device::<Cuda>::new(0).unwrap();
    assert_eq!(second.allocation_pool_memory().unwrap().unwrap(), idle);
    let second_stream = second.new_stream().unwrap();
    // SAFETY: allocation-only check, with no access to uninitialized values.
    let reloaded = unsafe { second_stream.alloc::<u8>(BYTES) }.unwrap();
    second_stream.synchronize().unwrap();
    drop(reloaded);
    second_stream.synchronize().unwrap();
    println!("CUDA_ALLOCATOR_PREFLIGHT_PASS bytes={BYTES} live={live:?} idle={idle:?}");
}
