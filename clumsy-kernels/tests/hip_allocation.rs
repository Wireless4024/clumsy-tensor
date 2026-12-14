#![cfg(feature = "hip")]
//! Regression for the first 12-byte checkpoint upload, without any device kernel.
use clumsy_kernels::hip::{
    HipContext,
    sys,
};

#[test]
#[ignore = "requires HIP; run explicitly with --ignored"]
fn allocation_policy_preserves_capability_and_copies_exactly() {
    assert!(
        !std::env::var("CLUMSY_HIP_FORCE_STREAM_ORDERED").is_ok_and(|v| v != "0"),
        "remove the force override for synchronous-policy qualification"
    );
    let context = HipContext::new(0).unwrap();
    let advertised = context
        .attribute(sys::hipDeviceAttribute_t_hipDeviceAttributeMemoryPoolsSupported)
        .unwrap()
        != 0;
    assert_eq!(context.capabilities().memory_pools, advertised);
    assert_eq!(
        context.capabilities().allocation,
        clumsy_gpu_driver::AllocationKind::Synchronous
    );
    let streams = [context.default_stream(), context.new_stream().unwrap()];
    for stream in streams {
        assert!(matches!(
            unsafe { stream.alloc_async::<u8>(12) },
            Err(clumsy_kernels::hip::HipError::Unsupported(_))
        ));
        for len in [12usize, 1, 255, 256, 4097] {
            let input: Vec<u8> = (0..len).map(|i| (i as u8).wrapping_mul(13).wrapping_add(7)).collect();
            let buffer = stream.clone_htod(&input).unwrap();
            let mut output = vec![0u8; len];
            stream.memcpy_dtoh(&buffer, &mut output).unwrap();
            assert_eq!(output, input);
            drop(buffer);
            context.check_err().unwrap();
        }
    }
    context.synchronize().unwrap();
    context.check_err().unwrap();
    let stream_ordered = context.capabilities().allocation == clumsy_gpu_driver::AllocationKind::StreamOrdered;
    assert!(!stream_ordered);
    println!("HIP_ALLOCATION_PASS: capability={advertised}, async_allocator={stream_ordered}, 10 exact round trips");
}

#[test]
#[ignore = "manual HIP allocator requalification; forced async mode may fault/reset the GPU"]
fn allocation_churn_round_trips_selected_policy() {
    let context = HipContext::new(0).unwrap();
    let forced = std::env::var("CLUMSY_HIP_FORCE_STREAM_ORDERED").is_ok_and(|value| value == "1");
    let expected = if forced {
        clumsy_gpu_driver::AllocationKind::StreamOrdered
    } else {
        clumsy_gpu_driver::AllocationKind::Synchronous
    };
    assert_eq!(context.capabilities().allocation, expected);
    let mut version = 0;
    unsafe {
        clumsy_kernels::hip::check(context.api().hipRuntimeGetVersion(&mut version)).unwrap();
    }
    println!(
        "HIP_CHURN_START: gfx={}, runtime={version}, pools={}, allocation={expected:?}",
        context.gfx_arch().unwrap(),
        context.capabilities().memory_pools
    );
    let streams = [context.default_stream(), context.new_stream().unwrap()];
    let mut checks = 0;
    // Retain mixed-size allocations, free alternating slots, then allocate/copy
    // into the holes. Check retained neighbors too: a tiny isolated copy can pass
    // while pool suballocation/copy churn corrupts adjacent live allocations.
    for round in 0..16usize {
        for (stream_index, stream) in streams.iter().enumerate() {
            let sizes = [12usize, 256 * 1024, 4097, 4 * 1024 * 1024, 255, 1024 * 1024];
            let mut live = Vec::new();
            for (slot, len) in sizes.into_iter().enumerate() {
                let input: Vec<u8> = (0..len)
                    .map(|i| {
                        ((i as u64).wrapping_mul(0x9e3779b97f4a7c15) >> 32) as u8
                            ^ (round * 17 + slot * 31 + stream_index * 43 + 7) as u8
                    })
                    .collect();
                let buffer = stream.clone_htod(&input).unwrap();
                live.push((input, buffer));
            }
            for slot in [1usize, 3, 5] {
                let (mut input, old) = live.remove(slot);
                drop(old);
                for byte in &mut input {
                    *byte = byte.wrapping_add(91);
                }
                let buffer = stream.clone_htod(&input).unwrap();
                live.insert(slot, (input, buffer));
            }
            for (slot, (input, buffer)) in live.iter().enumerate() {
                let mut output = vec![0u8; input.len()];
                stream.memcpy_dtoh(buffer, &mut output).unwrap();
                if let Some(index) = input.iter().zip(&output).position(|(a, b)| a != b) {
                    panic!(
                        "HIP_CHURN_MISMATCH: allocation={expected:?}, round={round}, slot={slot}, bytes={}, index={index}, expected={}, actual={}",
                        input.len(),
                        input[index],
                        output[index]
                    );
                }
                checks += 1;
            }
            drop(live);
            stream.synchronize().unwrap();
            context.check_err().unwrap();
        }
    }
    context.synchronize().unwrap();
    context.check_err().unwrap();
    println!("HIP_CHURN_PASS: allocation={expected:?}, {checks} exact mixed-size round trips on two streams");
}

#[test]
#[ignore = "requires HIP; run explicitly with --ignored"]
fn buffers_reject_other_streams_and_preserve_cleanup_errors() {
    use clumsy_kernels::hip::HipError;
    let context = HipContext::new(0).unwrap();
    let stream = context.new_stream().unwrap();
    let other = context.new_stream().unwrap();
    let mut buffer = stream.clone_htod(&[1u32, 2, 3]).unwrap();
    assert!(matches!(buffer.device_ptr(&other).err().unwrap(), HipError::Invalid(_)));
    assert!(matches!(
        buffer.device_ptr_mut(&other).err().unwrap(),
        HipError::Invalid(_)
    ));
    assert!(matches!(
        other.memcpy_htod(&mut buffer, &[9u32; 3]).unwrap_err(),
        HipError::Invalid(_)
    ));
    assert!(matches!(
        stream.memcpy_htod(&mut buffer, &[9u32; 4]).unwrap_err(),
        HipError::Invalid(_)
    ));
    let mut output = [9u32; 3];
    assert!(matches!(
        other.memcpy_dtoh(&buffer, &mut output).unwrap_err(),
        HipError::Invalid(_)
    ));
    assert_eq!(output, [9; 3]);
    let mut oversized = [9u32; 4];
    assert!(matches!(
        stream.memcpy_dtoh(&buffer, &mut oversized).unwrap_err(),
        HipError::Invalid(_)
    ));
    assert_eq!(oversized, [9; 4]);
    stream.memcpy_dtoh(&buffer, &mut output).unwrap();
    assert_eq!(output, [1, 2, 3]);
    assert!(unsafe { stream.alloc::<u32>(usize::MAX) }.is_err());
    let empty = unsafe { stream.alloc::<u32>(0) }.unwrap();
    assert!(empty.is_empty());
    context.record_err::<()>(Err(HipError::Native {
        api: clumsy_gpu_driver::NativeApi::Driver(clumsy_compute::launch::Backend::Hip),
        code: sys::hipError_t_hipErrorInvalidValue,
    }));
    drop(buffer);
    drop(empty);
    drop(other);
    drop(stream);
    assert_eq!(
        context.check_err().unwrap_err().code(),
        Some(sys::hipError_t_hipErrorInvalidValue)
    );
    context.check_err().unwrap();
}
