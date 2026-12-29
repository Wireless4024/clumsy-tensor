//! The radix sort against the standard library's stable sort: on the CPU owner
//! always, on each GPU owner when one is present.
use clumsy_misc::Device;
use clumsy_misc::sort::sort_pairs;

fn keys(len: usize, bits: u32, seed: u64) -> Vec<u32> {
    let mask = if bits >= 32 { u32::MAX } else { (1u32 << bits) - 1 };
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 32) as u32 & mask
        })
        .collect()
}
fn expected(keys: &[u32], values: &[u32], bits: u32) -> (Vec<u32>, Vec<u32>) {
    let mut order: Vec<usize> = (0..keys.len()).collect();
    let mask = u32::MAX >> (32 - bits.next_multiple_of(4));
    order.sort_by_key(|&index| keys[index] & mask);
    (
        order.iter().map(|&index| keys[index]).collect(),
        order.iter().map(|&index| values[index]).collect(),
    )
}
fn check_pairs(device: &Device, keys: &[u32], bits: u32, label: &str) {
    let values: Vec<u32> = (0..keys.len() as u32)
        .map(|index| index.wrapping_mul(2_654_435_761))
        .collect();
    assert_eq!(
        sort_pairs(device, keys, &values, bits).unwrap(),
        expected(keys, &values, bits),
        "{label}"
    );
}
fn check(device: &Device, large: usize) {
    for &(len, bits) in &[
        (0usize, 32u32),
        (1, 32),
        (15, 32),
        (4095, 32),
        (4096, 32),
        (4097, 32),
        (70_000, 32),
        (70_000, 20),
        (70_000, 1),
        (large, 32),
        (large, 12),
    ] {
        check_pairs(
            device,
            &keys(len, bits, 7),
            bits,
            &format!("random len {len} bits {bits}"),
        );
    }
    check_pairs(
        device,
        &vec![u32::MAX; 10_000],
        32,
        "real keys precede identical padding",
    );
    // Unused high bits are payload; low nibble ties cross wave and tile boundaries.
    let limit = clumsy_compute::sort::pairs::local_limit(device.as_ref().native_gpu().map(|gpu| gpu.backend));
    for (len, bits) in [(257, 9), (4097, 3), (limit, 19), (limit + 1, 19)] {
        check_pairs(device, &keys(len, 32, 17), bits, "rounded partial byte");
    }
    check_pairs(device, &(0..20_000u32).collect::<Vec<_>>(), 32, "sorted input");
    check_pairs(device, &(0..20_000u32).rev().collect::<Vec<_>>(), 32, "reversed input");
    check_pairs(device, &[u32::MAX, 0, u32::MAX, 1], 32, "extremes");
    // Keys above the sorted bit width are ignored, stably.
    let (sorted_keys, sorted_values) = sort_pairs(device, &[0x10, 0x01, 0x11, 0x00], &[0, 1, 2, 3], 4).unwrap();
    assert_eq!(
        (sorted_keys, sorted_values),
        (vec![0x10, 0x00, 0x01, 0x11], vec![0, 3, 1, 2])
    );
    assert!(sort_pairs(device, &[1, 2], &[1], 32).is_err());
    assert!(sort_pairs(device, &[1], &[1], 0).is_err());
    assert!(sort_pairs(device, &[1], &[1], 33).is_err());
}

#[test]
fn cpu_owner_sorts_stably() {
    check(&Device::Cpu, 300_000);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device; run explicitly with --ignored"]
fn cuda_owner_sorts_stably() {
    check(&Device::cuda(0).unwrap(), 1 << 22);
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires a HIP device and a published misc image; run explicitly with --ignored"]
fn hip_owner_sorts_stably() {
    check(&Device::hip(0).unwrap(), 1 << 22);
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn check_sort_owners(selector: clumsy_misc::DeviceSelector) -> clumsy_misc::Result<()> {
    use clumsy_misc::buffer::Buffer;
    use clumsy_misc::sort::{
        count_words,
        sort_device,
    };
    let device = clumsy_misc::open(selector)?;
    let other = clumsy_misc::open(selector)?;
    // Use a size that needs count scratch. Change one owner at a time, including the launch itself.
    let len = clumsy_compute::sort::pairs::local_limit(device.as_ref().native_gpu().map(|gpu| gpu.backend)) + 1;
    let input = vec![0; len * size_of::<u32>()].into_boxed_slice();
    for slot in 0..6 {
        let mut owners = [&device; 6];
        owners[slot] = &other;
        let [launch, keys, values, out_keys, out_values, scratch] = owners;
        let mut from = (Buffer::upload(keys, &input)?, Buffer::upload(values, &input)?);
        let mut to = (
            Buffer::new(out_keys, input.len())?,
            Buffer::new(out_values, input.len())?,
        );
        let mut counts = Buffer::new(scratch, count_words(len) * size_of::<u32>())?;
        let error = sort_device(launch, &mut from, &mut to, &mut counts, len, 32).unwrap_err();
        assert!(error.to_string().contains("launch owner"), "slot {slot}: {error}");
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device; run explicitly with --ignored"]
fn cuda_sort_rejects_mixed_owners() -> clumsy_misc::Result<()> {
    check_sort_owners(clumsy_misc::DeviceSelector::Cuda(0))
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires a HIP device; run explicitly with --ignored"]
fn hip_sort_rejects_mixed_owners() -> clumsy_misc::Result<()> {
    check_sort_owners(clumsy_misc::DeviceSelector::Hip(0))
}
