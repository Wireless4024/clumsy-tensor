//! Byte and GGML Q8_0 views share one allocation on both backends.
#[cfg(any(feature = "cuda", feature = "hip"))]
fn check<B: clumsy_gpu_driver::GpuBackend>() {
    use clumsy_compute::encoding::Q8_0;
    const BLOCK_BYTES: usize = size_of::<Q8_0>();
    let device = clumsy_gpu_driver::Device::<B>::new(0).unwrap();
    let stream = device.new_stream().unwrap();
    let bytes = stream.clone_htod(&[0u8; 2 * BLOCK_BYTES]).unwrap();
    let blocks = unsafe { bytes.reinterpret::<Q8_0>() }.unwrap();
    assert_eq!(blocks.len(), 2);
    assert_eq!(blocks.num_bytes(), 2 * BLOCK_BYTES);
    assert!(bytes.shares_allocation(&blocks));
    {
        let (raw, _raw_guard) = bytes.device_ptr(&stream).unwrap();
        let (typed, _typed_guard) = blocks.device_ptr(&stream).unwrap();
        assert_eq!(raw, typed);
    }
    assert!(unsafe { bytes.slice(0..BLOCK_BYTES - 1).unwrap().reinterpret::<Q8_0>() }.is_err());
    assert!(unsafe { bytes.slice(1..1 + BLOCK_BYTES).unwrap().reinterpret::<Q8_0>() }.is_err());
    drop(bytes);
    assert_eq!(stream.clone_dtoh(&blocks).unwrap(), [Q8_0::default(); 2]);
    drop(blocks);
    stream.synchronize().unwrap();
    device.check_err().unwrap();
    println!(
        "Q8_ALIAS_PASS {}: same pointer/allocation, 2 blocks, rejects misalignment/partial block, survives byte-handle drop",
        B::BACKEND.name()
    );
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn cuda_q8_alias() {
    check::<clumsy_gpu_driver::Cuda>();
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP"]
fn hip_q8_alias() {
    check::<clumsy_gpu_driver::Hip>();
}
