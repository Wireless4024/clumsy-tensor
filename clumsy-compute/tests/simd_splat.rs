use clumsy_compute::{
    BF16,
    BF16x2,
    F4E2M1FN,
    F4E2M1FNx2,
    F4E2M1FNx4,
    F8E4M3FN,
    F8E4M3FNx2,
    F8E4M3FNx4,
    F8E5M2,
    F8E5M2x2,
    F8E5M2x4,
    F8E8M0FNU,
    F16,
    F16x2,
    Simd128,
    Simd256,
    Simd512,
    VectorElement,
};

#[path = "common/byte_splat.rs"]
mod byte_splat;

#[test]
fn runtime_byte_splats_preserve_source_and_guards() {
    for count in [0, 1, 15, 16, 17, 255, 256, 257] {
        let input = (0..count + 32).map(|i| i as u8).collect::<Vec<_>>();
        let mut output = vec![0xa5u8; count * 16 + 32];
        unsafe {
            byte_splat::run(input.as_ptr().add(16), output.as_mut_ptr().add(16), count as u32);
        }
        let mut expected = vec![0xa5u8; output.len()];
        for i in 0..count {
            expected[16 + i * 16..16 + (i + 1) * 16].fill(input[16 + i]);
        }
        assert_eq!(output, expected);
        assert!(input.iter().enumerate().all(|(i, &v)| v == i as u8));
    }
}

// Independent reference: the initialized source bytes repeated by array position,
// not the implementation's word-replication or architecture helper.
fn check<T: VectorElement<16> + VectorElement<32> + VectorElement<64>>(value: T) {
    let bytes =
        unsafe { core::slice::from_raw_parts(core::ptr::from_ref(&value).cast::<u8>(), core::mem::size_of::<T>()) };
    macro_rules! width {
        ($packet:ident, $bytes:literal) => {{
            let packed = $packet::<T>::splat_bits(value);
            let got = packed.reinterpret::<u8>().into_buffer();
            for (i, byte) in got.into_iter().enumerate() {
                assert_eq!(byte, bytes[i % bytes.len()]);
            }
            assert_eq!(packed.into_words(), $packet::<T>::splat(value).into_words());
            assert_eq!(
                packed.into_words(),
                $packet::<T>::from_buffer(<T as VectorElement<$bytes>>::splat_buffer(value)).into_words()
            );
        }};
    }
    width!(Simd128, 16);
    width!(Simd256, 32);
    width!(Simd512, 64);
}

#[test]
fn every_byte_and_halfword_encoding_repeats_at_all_widths() {
    for x in 0..=u8::MAX {
        check(x);
        check(x as i8);
        check(F8E4M3FN::from_bits(x));
        check(F8E5M2::from_bits(x));
        check(F8E8M0FNU::from_bits(x));
        check(F4E2M1FN::from_bits(x));
        check(F4E2M1FNx2::from_bits(x));
    }
    for x in 0..=u16::MAX {
        check(x);
        check(x as i16);
        check(F16::from_bits(x));
        check(BF16::from_bits(x));
        check(F8E4M3FNx2::from_bits(x));
        check(F8E5M2x2::from_bits(x));
        check(F4E2M1FNx4::from_bits(x));
    }
}

#[test]
fn word_and_doubleword_formats_preserve_signed_zeros_nans_and_mixed_lanes() {
    for x in [
        0,
        1,
        u32::MAX,
        0x8000_0000,
        0x7f80_0001,
        0xffc1_2345,
        0x4000_3c00,
        0x5a31_e287,
    ] {
        check(x);
        check(x as i32);
        check(f32::from_bits(x));
        check(F16x2::from_bits(x));
        check(BF16x2::from_bits(x));
        check(F8E4M3FNx4::from_bits(x));
        check(F8E5M2x4::from_bits(x));
    }
    for x in [
        0,
        1,
        u64::MAX,
        0x8000_0000_0000_0000,
        0x7ff0_0000_0000_0001,
        0xfff8_1234_5678_9abc,
    ] {
        check(x);
        check(x as i64);
        check(f64::from_bits(x));
    }
    let mut state = 7u64;
    for _ in 0..4096 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        check(state);
        check(f64::from_bits(state));
        check(state as u32);
        check(f32::from_bits(state as u32));
    }
}

#[test]
fn splat_bits_is_const_for_every_storage_width_without_canonicalizing_values() {
    const BYTE: Simd512<u8> = Simd512::splat_bits(0xab);
    const HALFWORD: Simd256<i16> = Simd256::splat_bits(-1234);
    const WORD: Simd128<f32> = Simd128::splat_bits(f32::from_bits(0x7f80_1234));
    const DOUBLE: Simd512<f64> = Simd512::splat_bits(-0.0);
    const HALF: Simd128<F16> = Simd128::splat_bits(F16::from_bits(0x7c01));
    const PAIR: Simd512<F16x2> = Simd512::splat_bits(F16x2::from_bits(0x8000_7c01));
    const FP4: Simd256<F4E2M1FN> = Simd256::splat_bits(F4E2M1FN::from_bits(0xf2));
    const FP4PAIR: Simd256<F4E2M1FNx2> = Simd256::splat_bits(F4E2M1FNx2::from_bits(0xf2));
    const SCALE: Simd128<F8E8M0FNU> = Simd128::splat_bits(F8E8M0FNU::from_bits(0xff));
    assert_eq!(BYTE.into_buffer(), [0xab; 64]);
    assert_eq!(HALFWORD.into_buffer(), [-1234; 16]);
    assert_eq!(WORD.into_buffer().map(f32::to_bits), [0x7f80_1234; 4]);
    assert_eq!(DOUBLE.into_buffer().map(f64::to_bits), [0x8000_0000_0000_0000; 8]);
    assert_eq!(HALF.into_buffer().map(F16::to_bits), [0x7c01; 8]);
    assert_eq!(PAIR.into_buffer().map(F16x2::to_bits), [0x8000_7c01; 16]);
    assert_eq!(FP4.into_buffer().map(F4E2M1FN::to_bits), [2; 32]);
    assert_eq!(FP4PAIR.into_buffer().map(F4E2M1FNx2::to_bits), [0xf2; 32]);
    assert_eq!(SCALE.into_buffer().map(F8E8M0FNU::to_bits), [0xff; 16]);
}

#[derive(Clone, Copy)]
#[repr(transparent)]
struct Wide([u8; 16]);
macro_rules! wide {
    ($bytes:literal, $count:literal) => {
        unsafe impl VectorElement<$bytes> for Wide {
            const VALUES: usize = $count;
            const LOGICAL_ELEMENTS: usize = $count;
            type Buffer = [Self; $count];
            type Mapped<U: Copy> = [U; $count];
            #[inline(always)]
            fn mapped<U: Copy>(f: impl FnMut(usize) -> U) -> Self::Mapped<U> {
                core::array::from_fn(f)
            }
            #[inline(always)]
            fn gather(f: impl FnMut(usize) -> Self) -> Self::Buffer {
                core::array::from_fn(f)
            }
            fn splat_buffer(value: Self) -> Self::Buffer {
                [value; $count]
            }
        }
    };
}
wide!(16, 1);
wide!(32, 2);
wide!(64, 4);

#[test]
fn downstream_wide_elements_need_neither_default_nor_vectorbits() {
    const VALUE: Wide = Wide([1, 2, 3, 4, 5, 6, 7, 8, 17, 18, 19, 20, 21, 22, 23, 24]);
    const PACKET: Simd512<Wide> = Simd512::splat_bits(VALUE);
    check(VALUE);
    assert!(PACKET.into_buffer().iter().all(|v| v.0 == VALUE.0));
}
