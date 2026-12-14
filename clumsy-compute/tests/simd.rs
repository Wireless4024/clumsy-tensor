use clumsy_compute::memory::{
    Global,
    Memory,
    MemoryValue,
};
use clumsy_compute::{
    BF16,
    BF16x2,
    Cast,
    DenseBlock,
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
    simd::*,
};
use core::mem::{
    align_of,
    size_of,
};

#[repr(align(64))]
struct Bytes([u8; 256]);

#[test]
fn widths_counts_and_default_are_compile_time_facts() {
    macro_rules! check {
        ($packet:ident, $bytes:literal, $ty:ty, $logical:literal) => {
            assert_eq!(size_of::<$packet<$ty>>(), $bytes);
            assert_eq!(align_of::<$packet<$ty>>(), $bytes);
            assert_eq!(size_of::<<$ty as VectorElement<$bytes>>::Buffer>(), $bytes);
            assert_eq!($packet::<$ty>::VALUES, $bytes / size_of::<$ty>());
            assert_eq!(
                $packet::<$ty>::LOGICAL_ELEMENTS,
                $bytes / size_of::<$ty>() * $logical
            );
            assert_eq!(clumsy_compute::memory::alignment::<$packet<$ty>>(), $bytes);
        };
    }
    macro_rules! types { ($($ty:ty => $logical:literal),+ $(,)?) => { $(
        check!(Simd128, 16, $ty, $logical); check!(Simd256, 32, $ty, $logical); check!(Simd512, 64, $ty, $logical);
    )+ }; }
    types!(u8=>1,i8=>1,u16=>1,i16=>1,u32=>1,i32=>1,u64=>1,i64=>1,f32=>1,f64=>1,
        F16=>1,BF16=>1,F8E4M3FN=>1,F8E5M2=>1,F8E8M0FNU=>1,F4E2M1FN=>1,
        F16x2=>2,BF16x2=>2,F8E4M3FNx2=>2,F8E5M2x2=>2,F8E4M3FNx4=>4,
        F8E5M2x4=>4,F4E2M1FNx2=>2,F4E2M1FNx4=>4);
    let expected = if cfg!(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "avx512f"
    )) {
        64
    } else if cfg!(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "avx2"
    )) {
        32
    } else {
        16
    };
    assert_eq!(ACTIVE_SIMD_BYTES, expected);
    assert_eq!(size_of::<ActiveSimd<u8>>(), expected);
    assert_eq!(size_of::<Simd128<f32>>(), 16); // Never hidden by active width.
}

#[test]
fn every_half_encoding_survives_buffers_maps_and_reinterpretation() {
    macro_rules! check {
        ($packet:ident, $pairs:literal) => {
            for code in 0..=u16::MAX {
                let values: [F16x2; $pairs] = core::array::from_fn(|i| {
                    F16x2::from_bits(
                        u32::from(code.wrapping_add(i as u16 * 17))
                            | (u32::from(code.rotate_left(7).wrapping_add(i as u16 * 29)) << 16),
                    )
                });
                let packet = $packet::<F16x2>::from_buffer(values);
                let words = packet.into_words();
                assert_eq!(
                    packet.into_buffer().map(F16x2::to_bits),
                    values.map(F16x2::to_bits)
                );
                assert_eq!($packet::<F16x2>::from_words(words).into_words(), words);
                assert_eq!(
                    packet.reinterpret::<BF16x2>().reinterpret::<F16x2>().into_words(),
                    words
                );
                let swapped = packet.map(|p| {
                    let [a, b] = p.lanes();
                    F16x2::from_lanes([b, a])
                });
                assert_eq!(
                    swapped.into_buffer().map(F16x2::to_bits),
                    values.map(|p| p.to_bits().rotate_left(16))
                );
                let h = F16::from_bits(code);
                assert!(
                    $packet::<F16>::splat(h)
                        .into_buffer()
                        .iter()
                        .all(|x| x.to_bits() == code)
                );
                assert!(
                    $packet::<BF16>::splat(BF16::from_bits(code))
                        .into_buffer()
                        .iter()
                        .all(|x| x.to_bits() == code)
                );
            }
        };
    }
    check!(Simd128, 4);
    check!(Simd256, 8);
    check!(Simd512, 16);
}

#[test]
fn raw_words_cover_all_packed_encodings_and_scalar_fp4_stays_canonical() {
    for code in 0..=u16::MAX {
        macro_rules! pair {
            ($ty:ty) => {
                let p = Simd128::<$ty>::splat(<$ty>::from_bits(code));
                assert!(p.into_buffer().iter().all(|x| x.to_bits() == code));
                assert_eq!(
                    p.reinterpret::<u8>().reinterpret::<$ty>().into_words(),
                    p.into_words()
                );
            };
        }
        pair!(F8E4M3FNx2);
        pair!(F8E5M2x2);
        pair!(F4E2M1FNx4);
    }
    for code in 0..=u8::MAX {
        for packet in [
            Simd128::<F4E2M1FN>::splat(F4E2M1FN::from_bits(code)),
            Simd128::from_buffer([F4E2M1FN::from_bits(code); 16]),
        ] {
            assert!(packet.into_buffer().iter().all(|x| x.to_bits() == code & 15));
            assert!(packet.reinterpret::<u8>().into_buffer().iter().all(|x| x & 240 == 0));
        }
        let p = Simd128::<F4E2M1FNx2>::splat(F4E2M1FNx2::from_bits(code));
        assert!(p.into_buffer().iter().all(|x| x.to_bits() == code));
        let s = Simd128::<F8E8M0FNU>::splat(F8E8M0FNU::from_bits(code));
        assert!(s.into_buffer().iter().all(|x| x.to_bits() == code));
    }
    assert_eq!(clumsy_compute::DType::F4E2M1FN.storage_bytes(3), Some(3));
}

#[test]
fn buffer_conversion_reuses_the_existing_packed_rules() {
    for code in 0..=u16::MAX {
        let input = core::array::from_fn(|i| {
            F16x2::from_bits(u32::from(code) | ((u32::from(code.rotate_left(i as u32 + 1))) << 16))
        });
        let got = Simd128::<F16x2>::from_buffer(input)
            .map(|p| p.conv::<F8E4M3FNx2>().conv::<F16x2>())
            .into_buffer();
        let expected = input.map(|p| p.conv::<F8E4M3FNx2>().conv::<F16x2>());
        assert_eq!(got.map(F16x2::to_bits), expected.map(F16x2::to_bits));
    }
}

#[test]
fn shared_maps_invoke_each_stored_value_once_in_order() {
    macro_rules! constructors {
        ($ty:ty, $lanes:literal) => {{
            let mut visits = 0;
            let mapped = <$ty as VectorElement<16>>::mapped(|index| {
                assert_eq!(index, visits);
                visits += 1;
                (index as u32).wrapping_mul(0x0101_0101)
            });
            assert_eq!(visits, $lanes);
            assert_eq!(
                mapped,
                core::array::from_fn::<_, $lanes, _>(|i| (i as u32) * 0x0101_0101)
            );
            visits = 0;
            let gathered = <$ty as VectorElement<16>>::gather(|index| {
                assert_eq!(index, visits);
                visits += 1;
                (index * 73 + 129) as $ty
            });
            assert_eq!(visits, $lanes);
            assert_eq!(
                gathered,
                core::array::from_fn::<_, $lanes, _>(|i| (i * 73 + 129) as $ty)
            );
        }};
    }
    constructors!(u8, 16);
    constructors!(u16, 8);
    let input = Simd128::<u32>::from_buffer([1, 2, 3, 4]);
    let mut visits = 0u32;
    let mapped = input.map(|v| {
        visits += 1;
        assert_eq!(v, visits);
        v * 2
    });
    assert_eq!(visits, 4);
    assert_eq!(mapped.into_buffer(), [2, 4, 6, 8]);
    visits = 0;
    let output = input.map2(mapped, |a, b| {
        visits += 1;
        assert_eq!(a, visits);
        assert_eq!(b, 2 * visits);
        a + b
    });
    assert_eq!(visits, 4);
    assert_eq!(output.into_buffer(), [3, 6, 9, 12]);
    fn generic<V: DenseBlock<Element = u32>>(v: V) -> V {
        v.map(|x| x.wrapping_add(1))
    }
    assert_eq!(generic(input).into_buffer(), [2, 3, 4, 5]);
}

#[test]
fn auto_and_unaligned_access_accept_byte_offsets_without_overread() {
    unsafe fn generic_load<V: MemoryValue>(p: *const u8) -> V {
        Global::from(p).load_unaligned()
    }
    macro_rules! check {
        ($packet:ident, $bytes:literal) => {
            for offset in [0, 1, 2, 4, 8, 16, 31, 32, 48, 63, 64] {
                let input = Bytes(core::array::from_fn(|i| (i * 37 + 11) as u8));
                let mut output = Bytes([165; 256]);
                for mode in 0..3 {
                    let p = unsafe {
                        match mode {
                            0 => $packet::<u8>::load(&Global::from(&input.0[offset..])),
                            1 => $packet::<u8>::load_unaligned(&Global::from(&input.0[offset..])),
                            _ => generic_load::<$packet<u8>>(input.0.as_ptr().add(offset)),
                        }
                    };
                    assert_eq!(p.into_buffer(), input.0[offset..offset + $bytes]);
                    unsafe {
                        if mode == 0 {
                            p.store(&Global::from(&mut output.0[offset..]));
                        } else {
                            p.store_unaligned(&Global::from(&mut output.0[offset..]));
                        }
                    }
                    assert_eq!(
                        &output.0[offset..offset + $bytes],
                        &input.0[offset..offset + $bytes]
                    );
                    assert!(
                        output.0[..offset]
                            .iter()
                            .chain(&output.0[offset + $bytes..])
                            .all(|&x| x == 165)
                    );
                }
                // Entire input is loaded by value before overwriting the same range.
                let original = output.0;
                unsafe {
                    let p = $packet::<u8>::load(&Global::from(&output.0[offset..]));
                    p.store(&Global::from(&mut output.0[offset..]));
                }
                assert_eq!(output.0, original);
            }
            // Last valid byte is exactly the end of a short allocation.
            let input = vec![17u8; $bytes + 1].into_boxed_slice();
            let mut output = vec![29u8; $bytes + 1].into_boxed_slice();
            unsafe {
                let v = $packet::<u8>::load(&Global::from(&input[1..]));
                v.store(&Global::from(&mut output[1..]));
            }
            assert_eq!(output[0], 29);
            assert!(output[1..].iter().all(|&x| x == 17));
        };
    }
    check!(Simd128, 16);
    check!(Simd256, 32);
    check!(Simd512, 64);
}

#[test]
fn aligned_access_and_internal_weakly_aligned_buffer_are_separate() {
    macro_rules! check {
        ($packet:ident, $bytes:literal) => {
            let input = Bytes(core::array::from_fn(|i| i as u8));
            let mut output = Bytes([165; 256]);
            for offset in [0, 64, 128] {
                unsafe {
                    let v = $packet::<u8>::load_aligned(&Global::from(&input.0[offset..]));
                    v.store_aligned(&Global::from(&mut output.0[offset..]));
                }
                assert_eq!(
                    &output.0[offset..offset + $bytes],
                    &input.0[offset..offset + $bytes]
                );
            }
        };
    }
    check!(Simd128, 16);
    check!(Simd256, 32);
    check!(Simd512, 64);
    assert_eq!(align_of::<[F16x2; 4]>(), 4);
    assert_eq!(align_of::<Simd128<F16x2>>(), 16);
    #[repr(C, align(16))]
    struct Misaligned {
        prefix: u32,
        values: [F16x2; 4],
    }
    let v = Misaligned {
        prefix: 0,
        values: [F16x2::from_bits(0x4000_3c00); 4],
    };
    assert_eq!(v.values.as_ptr() as usize % 16, 4);
    assert_eq!(
        Simd128::<F16x2>::from_buffer(v.values)
            .into_buffer()
            .map(F16x2::to_bits),
        [0x4000_3c00; 4]
    );
}

#[test]
fn ordinary_float_operators_preserve_scalar_semantics() {
    macro_rules! check {
        ($packet:ident,$ty:ty,$bits:ty,$n:literal,$special:expr) => {{
            let special: &[$bits] = &$special;
            for trial in 0..128usize {
                let a: [$ty; $n] = core::array::from_fn(|i| <$ty>::from_bits(special[(i + trial) % special.len()]));
                let b: [$ty; $n] =
                    core::array::from_fn(|i| <$ty>::from_bits(special[(i * 3 + trial + 1) % special.len()]));
                let x = $packet::<$ty>::from_buffer(a);
                let y = $packet::<$ty>::from_buffer(b);
                for (got, op) in [(x + y, 0), (x - y, 1), (x * y, 2), (x / y, 3)] {
                    for (i, &value) in got.into_buffer().iter().enumerate() {
                        let want = match op {
                            0 => a[i] + b[i],
                            1 => a[i] - b[i],
                            2 => a[i] * b[i],
                            _ => a[i] / b[i],
                        };
                        assert!(
                            value.to_bits() == want.to_bits() || (value.is_nan() && want.is_nan()),
                            "operator {op}, lane {i}"
                        );
                    }
                }
            }
        }};
    }
    let f = [
        0u32, 0x80000000, 1, 0x7fffff, 0x800000, 0x3f800000, 0x3fc00000, 0x7f7fffff, 0x7f800000, 0xff800000,
        0x7fc12345, 0x7f800001,
    ];
    let d = [
        0u64,
        0x8000000000000000,
        1,
        0xfffffffffffff,
        0x10000000000000,
        0x3ff0000000000000,
        0x3ff8000000000000,
        0x7fefffffffffffff,
        0x7ff0000000000000,
        0xfff0000000000000,
        0x7ff8123456789abc,
        0x7ff0000000000001,
    ];
    check!(Simd128, f32, u32, 4, f);
    check!(Simd256, f32, u32, 8, f);
    check!(Simd512, f32, u32, 16, f);
    check!(Simd128, f64, u64, 2, d);
    check!(Simd256, f64, u64, 4, d);
    check!(Simd512, f64, u64, 8, d);
}

#[test]
fn downstream_owned_element_can_supply_its_buffer_without_scalar_membership() {
    #[derive(Clone, Copy)]
    #[repr(transparent)]
    struct Code(u32);
    // Same layout as u32; the buffer is an exact initialized array, all bits valid.
    unsafe impl VectorElement<16> for Code {
        const VALUES: usize = 4;
        const LOGICAL_ELEMENTS: usize = 4;
        type Buffer = [Code; 4];
        type Mapped<U: Copy> = [U; 4];
        #[inline(always)]
        fn mapped<U: Copy>(f: impl FnMut(usize) -> U) -> Self::Mapped<U> {
            core::array::from_fn(f)
        }
        #[inline(always)]
        fn gather(f: impl FnMut(usize) -> Self) -> Self::Buffer {
            core::array::from_fn(f)
        }
        fn splat_buffer(value: Self) -> Self::Buffer {
            [value; 4]
        }
    }
    unsafe impl VectorBits for Code {}
    let value = Simd128::<Code>::splat(Code(7));
    assert_eq!(value.map(|x| Code(x.0 + 1)).into_buffer().map(|x| x.0), [8; 4]);
    let copy = Simd128::<Code>::from_words(value.into_words());
    assert_eq!(copy.into_buffer().map(|x| x.0), [7; 4]);
}
