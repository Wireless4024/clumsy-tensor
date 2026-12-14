#[cfg(feature = "alloc")]
#[path = "support/stack_memory.rs"]
mod stack_memory;
use clumsy_compute::{
    memory::Global,
    rng,
};
#[cfg(feature = "alloc")]
use stack_memory::Buffer;

#[test]
fn checked_fill_rejects_invalid_ranges_before_transform_or_store() {
    let called = core::cell::Cell::new(false);
    let mut output = [0xdeadbeefu32; 4];
    unsafe {
        assert_eq!(
            rng::try_fill_blocks::<u32, 0>(Global::from(&mut output), 1, 0, 0, 0, |_| {
                called.set(true);
                []
            }),
            None
        );
        assert_eq!(
            rng::try_fill_blocks::<u32, 4>(Global::from(&mut output), 2, 0, 0, u64::MAX, |words| {
                called.set(true);
                words
            }),
            None
        );
        assert_eq!(
            rng::try_fill_blocks::<u32, 4>(Global::from(core::ptr::null_mut::<u32>()), 0, 0, 0, u64::MAX, |words| {
                called.set(true);
                words
            }),
            Some(())
        );
        assert!(!called.get());
        assert_eq!(output, [0xdeadbeef; 4]);
        assert_eq!(
            rng::try_fill_blocks::<u32, 4>(Global::from(&mut output[1..]), 1, 7, 9, u64::MAX, |words| words),
            Some(())
        );
    }
    assert_eq!(
        output,
        [0xdeadbeef, rng::block(7, 9, u64::MAX / 4)[3], 0xdeadbeef, 0xdeadbeef]
    );
}

#[test]
fn random123_known_answers() {
    // Random123 tests/kat_vectors, commit 9545ff6413f258be2f04c1d319d99aaef7521150.
    // Copyright 2010-2012, D. E. Shaw Research; BSD-3-Clause, see ../LICENSE-Random123.txt.
    const IDENTITY: [u32; 4] = rng::philox4x32::<0>([1, 2, 3, 4], [5, 6]);
    assert_eq!(IDENTITY, [1, 2, 3, 4]);
    for (counter, key, seven, ten) in [
        (
            [0; 4],
            [0; 2],
            [0x5f6fb709, 0x0d893f64, 0x4f121f81, 0x4f730a48],
            [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8],
        ),
        (
            [u32::MAX; 4],
            [u32::MAX; 2],
            [0x5207ddc2, 0x45165e59, 0x4d8ee751, 0x8c52f662],
            [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd],
        ),
        (
            [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344],
            [0xa4093822, 0x299f31d0],
            [0x4dfccaba, 0x190a87f0, 0xc47362ba, 0xb6b5242a],
            [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1],
        ),
    ] {
        assert_eq!(rng::philox4x32::<7>(counter, key), seven);
        assert_eq!(rng::philox4x32::<10>(counter, key), ten);
    }
}

#[test]
fn conversion_endpoints_and_normal_tail_are_finite() {
    assert_eq!(rng::uniform_f32(0), 0.);
    assert_eq!(rng::uniform_f32(u32::MAX), 1. - 2f32.powi(-24));
    assert_eq!(rng::uniform_f64(0), 0.);
    assert_eq!(rng::uniform_f64(u64::MAX), 1. - 2f64.powi(-53));
    assert_eq!(rng::radial_f32(0), 2f32.powi(-33));
    assert_eq!(rng::radial_f64(0), 2f64.powi(-65));
    assert_eq!(rng::radial_f32(u32::MAX), 1.);
    assert_eq!(rng::radial_f64(u64::MAX), 1.);
    let pair = rng::normal_f32(0, 0);
    assert!(pair[1] > 6.76 && pair[1] < 6.77);
    for angle in [
        0,
        1,
        0x20000000,
        0x40000000,
        0x60000000,
        0x80000000,
        0xc0000000,
        u32::MAX,
    ] {
        for radius in [0, 1, 0x80000000, u32::MAX] {
            assert!(rng::normal_f32(angle, radius).iter().all(|v| v.is_finite()));
        }
    }
}

#[test]
fn f32_normal_transform_matches_high_precision_oracle_over_all_quadrants() {
    for i in 0..=65536u64 {
        let word = (i * u32::MAX as u64 / 65536) as u32;
        let a = (word as i32) as f32 * 2f32.powi(-31) + 2f32.powi(-32);
        let radius = rng::radial_f32(0x13579bdf) as f64;
        let r = (-2. * radius.ln()).sqrt();
        let (sin, cos) = (core::f64::consts::PI * a as f64).sin_cos();
        let got = rng::normal_f32(word, 0x13579bdf);
        assert!((got[0] as f64 - r * sin).abs() < 6e-7, "angle {word:x}: {got:?}");
        assert!((got[1] as f64 - r * cos).abs() < 6e-7, "angle {word:x}: {got:?}");
    }
}

#[test]
fn f64_normal_transform_matches_reference_over_all_quadrants() {
    let check = |word| {
        let a = (word as i64) as f64 * 2f64.powi(-63) + 2f64.powi(-64);
        let (sin, cos) = (core::f64::consts::PI * a).sin_cos();
        for radius in [0, 1, 0x13579bdf2468ace0, 1u64 << 63, u64::MAX] {
            let r = (-2. * rng::radial_f64(radius).ln()).sqrt();
            let got = rng::normal_f64(word, radius);
            let tolerance = 4. * f64::EPSILON * r.max(1.);
            assert!(
                (got[0] - r * sin).abs() <= tolerance,
                "angle {word:x}, radius {radius:x}: {got:?}"
            );
            assert!(
                (got[1] - r * cos).abs() <= tolerance,
                "angle {word:x}, radius {radius:x}: {got:?}"
            );
        }
    };
    for i in 0..=65536u128 {
        check((i * u64::MAX as u128 / 65536) as u64);
    }
    for boundary in [0u64, 1 << 61, 1 << 62, 3 << 61, 1 << 63, 5 << 61, 3 << 62, 7 << 61] {
        for delta in [0, 1, 1023, 1024] {
            check(boundary.wrapping_add(delta));
            check(boundary.wrapping_sub(delta));
        }
    }
}

#[test]
fn split_ranges_preserve_samples_and_canaries_across_counter_carry() {
    for offset in [0, 1, 3, 4 * u32::MAX as u64 - 1, u64::MAX - 18] {
        let mut whole = [u32::MAX; 21];
        let mut split = whole;
        unsafe {
            rng::fill_blocks::<_, 4>(Global::from(&mut whole[1..]), 19, 7, 9, offset, |v| v);
            rng::fill_blocks::<_, 4>(Global::from(&mut split[1..]), 7, 7, 9, offset, |v| v);
            rng::fill_blocks::<_, 4>(Global::from(&mut split[8..]), 12, 7, 9, offset + 7, |v| v);
            rng::fill_blocks::<u32, 4>(Global::from(core::ptr::null_mut::<u32>()), 0, 7, 9, u64::MAX, |v| v);
        }
        assert_eq!(whole, split);
        assert_eq!((whole[0], whole[20]), (u32::MAX, u32::MAX));
    }
    assert_eq!(rng::groups(u64::MAX, 2, 4), None);
    assert_eq!(rng::groups(u64::MAX, 1, 4), Some(1));
}

#[test]
fn memory_destinations_preserve_unaligned_cpu_writes_and_batch_boundaries() {
    #[repr(align(64))]
    struct Aligned([u8; 1152]);
    for len in [0usize, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257] {
        for physical in [0usize, 1, 2, 3, 4, 8, 16] {
            for offset in [
                0,
                1,
                3,
                4 * u32::MAX as u64 - 3,
                u64::MAX - len.saturating_sub(1) as u64,
            ] {
                let mut raw = Aligned([0x5a; 1152]);
                unsafe {
                    rng::fill_blocks::<u32, 4>(
                        Global::from(raw.0.as_mut_ptr().add(physical).cast::<u32>()),
                        len,
                        17,
                        91,
                        offset,
                        |v| v,
                    );
                }
                for i in 0..len {
                    let at = offset + i as u64;
                    let expected = rng::block(17, 91, at / 4)[(at % 4) as usize];
                    assert_eq!(&raw.0[physical + 4 * i..physical + 4 * i + 4], &expected.to_ne_bytes());
                }
                assert!(
                    raw.0[..physical]
                        .iter()
                        .chain(&raw.0[physical + 4 * len..])
                        .all(|&v| v == 0x5a)
                );
            }
        }
    }
}

#[cfg(feature = "alloc")]
#[test]
fn rng_memory_stores_preserve_stack_guards() {
    use clumsy_compute::memory::Memory;
    fn check<const N: usize>() {
        for len in [0usize, 1, 4, 31, 32, 33, 65, 257] {
            for (physical, offset) in [(1usize, 3u64), (4, 0)] {
                let mut scratch_storage = Buffer::<u32, 262>::new();
                let scratch = scratch_storage.memory();
                unsafe {
                    scratch.set(physical - 1, u32::MAX);
                    scratch.set(physical + len, u32::MAX);
                    rng::fill_blocks::<u32, N>(scratch.offset_elements(physical), len, 17, 91, offset, |v| {
                        core::array::from_fn(|i| v[i])
                    });
                    assert_eq!(scratch.get(physical - 1), u32::MAX);
                    for i in 0..len {
                        let at = offset + i as u64;
                        assert_eq!(
                            scratch.get(physical + i),
                            rng::block(17, 91, at / N as u64)[(at % N as u64) as usize]
                        );
                    }
                    assert_eq!(scratch.get(physical + len), u32::MAX);
                }
            }
        }
    }
    check::<2>();
    check::<4>();
}
