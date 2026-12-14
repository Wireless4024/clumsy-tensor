use clumsy_compute::{
    BF16,
    BF16x2,
    F8E4M3FN,
    F8E4M3FNx2,
    F8E5M2,
    F8E5M2x2,
    F16,
    F16x2,
    subgroup::{
        self,
        ShuffleValue,
    },
};

fn roundtrip<T: ShuffleValue>(bits: u64) {
    let value = T::from_shuffle_bits(bits);
    let mask = u64::MAX >> (64 - size_of::<T>() * 8);
    assert_eq!(
        T::from_shuffle_bits(value.shuffle_bits()).shuffle_bits() & mask,
        bits & mask
    );
}
#[test]
fn every_narrow_bit_pattern_and_wide_special_payload_roundtrips() {
    for bits in 0..=u16::MAX as u64 {
        roundtrip::<u16>(bits);
        roundtrip::<i16>(bits);
        roundtrip::<F16>(bits);
        roundtrip::<BF16>(bits);
        roundtrip::<F8E4M3FNx2>(bits);
        roundtrip::<F8E5M2x2>(bits);
        if bits <= 255 {
            roundtrip::<u8>(bits);
            roundtrip::<i8>(bits);
            roundtrip::<F8E4M3FN>(bits);
            roundtrip::<F8E5M2>(bits);
        }
    }
    for bits in [
        0,
        1,
        u64::MAX,
        0x80000000,
        0x8000000000000000,
        0x7f800001,
        0xffc01234,
        0x7ff0000000000001,
        0xfff8123412341234,
        0x7e558001,
        0xdeadbeef01234567,
    ] {
        roundtrip::<u32>(bits);
        roundtrip::<i32>(bits);
        roundtrip::<f32>(bits);
        roundtrip::<u64>(bits);
        roundtrip::<i64>(bits);
        roundtrip::<f64>(bits);
        roundtrip::<F16x2>(bits);
        roundtrip::<BF16x2>(bits);
    }
}
#[test]
fn host_calls_cannot_silently_pass_as_collective_emulation() {
    let calls: [fn(); 6] = [
        || unsafe {
            subgroup::shuffle::<32, _>(1, 7u32, 0);
        },
        || unsafe {
            subgroup::shuffle_up::<16, _>(1, 7u64, 0);
        },
        || unsafe {
            subgroup::shuffle_down::<8, _>(1, 7f32, 0);
        },
        || unsafe {
            subgroup::shuffle_xor::<1, _>(1, 7f64, 0);
        },
        || unsafe {
            subgroup::ballot(1, true);
        },
        || unsafe {
            subgroup::sync(1);
        },
    ];
    for call in calls {
        assert!(std::panic::catch_unwind(call).is_err());
    }
    assert_eq!(subgroup::lane_id(), 0);
}
