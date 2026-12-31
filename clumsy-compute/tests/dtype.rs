use clumsy_compute::BigDecimal;
use clumsy_compute::{
    BigInteger,
    Complex,
    DType,
    FloatExpansion,
    FloatExpansion32,
    FloatExpansion64,
    Scalar,
    UBigInteger,
};
use core::num::NonZeroU32;

fn check<T: Scalar>(dtype: DType, bytes: usize) {
    assert_eq!(T::DTYPE, dtype);
    assert_eq!(dtype.size_in_bytes(), bytes);
    assert_eq!(dtype.size_in_bytes(), size_of::<T>());
}

#[test]
fn native_scalars_have_one_shared_identity_and_exact_storage_width() {
    check::<u8>(DType::U8, 1);
    check::<i8>(DType::I8, 1);
    check::<u16>(DType::U16, 2);
    check::<i16>(DType::I16, 2);
    check::<clumsy_compute::U24>(DType::U24, 3);
    check::<u32>(DType::U32, 4);
    check::<i32>(DType::I32, 4);
    check::<u64>(DType::U64, 8);
    check::<i64>(DType::I64, 8);
    check::<f32>(DType::F32, 4);
    check::<f64>(DType::F64, 8);
    check::<Complex<f32>>(DType::C64, 8);
    check::<Complex<f64>>(DType::C128, 16);
    check::<Complex<BigDecimal<3>>>(DType::CDECIMAL128, 32);
    check::<Complex<BigDecimal<15>>>(DType::CDECIMAL512, 128);
    assert_eq!(clumsy_compute::memory::alignment::<Complex<BigDecimal<3>>>(), 4);
    assert_eq!(clumsy_compute::memory::alignment::<Complex<BigDecimal<15>>>(), 4);
    assert_eq!(align_of::<Complex<f32>>(), align_of::<f32>());
    assert_eq!(align_of::<Complex<f64>>(), align_of::<f64>());
    assert_eq!(clumsy_compute::memory::alignment::<Complex<f64>>(), align_of::<f64>());
    assert_eq!(clumsy_compute::memory::alignment::<[f64; 2]>(), 16);
}

#[test]
fn equal_width_does_not_mean_equal_datatype() {
    assert_eq!(DType::F32.size_in_bytes(), DType::U32.size_in_bytes());
    assert_ne!(DType::F32, DType::U32);
    assert_ne!(DType::U32, DType::I32);
    const WIDTH: usize = DType::F64.size_in_bytes();
    assert_eq!(WIDTH, 8);
}

#[test]
fn dtype_representatives_are_unique_and_const_usable() {
    const TABLE: [usize; DType::COUNT] = {
        let mut sizes = [0; DType::COUNT];
        let mut i = 0;
        while i < DType::COUNT {
            sizes[i] = DType::ALL[i].size_in_bytes();
            i += 1;
        }
        sizes
    };
    assert_eq!(DType::COUNT, 25);
    for (i, dtype) in DType::ALL.into_iter().enumerate() {
        assert_eq!(TABLE[i], dtype.size_in_bytes());
        assert!(
            !DType::ALL[..i]
                .iter()
                .any(|other| core::mem::discriminant(other) == core::mem::discriminant(&dtype))
        );
    }
}

#[test]
fn expansion_descriptors_count_components_without_expanding_the_catalog() {
    const FOUR: DType = DType::FloatExpansion64 {
        limbs: NonZeroU32::new(4).unwrap(),
    };
    const BYTES: usize = FOUR.size_in_bytes();
    assert_eq!(BYTES, 32);
    for limbs in [1, 2, 3, 4, 5, 8, 16, 17, 256] {
        for (dtype, bytes) in [
            (
                DType::FloatExpansion32 {
                    limbs: NonZeroU32::new(limbs).unwrap(),
                },
                4,
            ),
            (
                DType::FloatExpansion64 {
                    limbs: NonZeroU32::new(limbs).unwrap(),
                },
                8,
            ),
        ] {
            assert_eq!(dtype.bit_width(), 8 * bytes as u64 * u64::from(limbs));
            assert_eq!(dtype.size_in_bytes(), bytes * limbs as usize);
            assert_eq!(dtype.storage_bytes(3), Some(3 * bytes * limbs as usize));
        }
    }
    assert_ne!(DType::FloatExpansion32 { limbs: NonZeroU32::MIN }, DType::F32);
    assert_ne!(DType::FloatExpansion64 { limbs: NonZeroU32::MIN }, DType::F64);
    assert_eq!(FOUR.storage_bytes(usize::MAX), None);
    assert!(DType::ALL.contains(&DType::FloatExpansion32 { limbs: NonZeroU32::MIN }));
    assert!(DType::ALL.contains(&DType::FloatExpansion64 { limbs: NonZeroU32::MIN }));
}

#[test]
fn composite_backings_have_compile_time_sizes_and_exact_scalar_identity() {
    use clumsy_compute::memory::{
        Global,
        MemoryInfo,
    };
    check::<FloatExpansion32<1>>(DType::FloatExpansion32 { limbs: NonZeroU32::MIN }, 4);
    check::<FloatExpansion<f32, 3>>(
        DType::FloatExpansion32 {
            limbs: NonZeroU32::new(3).unwrap(),
        },
        12,
    );
    check::<FloatExpansion32<17>>(
        DType::FloatExpansion32 {
            limbs: NonZeroU32::new(17).unwrap(),
        },
        68,
    );
    check::<FloatExpansion64<1>>(DType::FloatExpansion64 { limbs: NonZeroU32::MIN }, 8);
    check::<FloatExpansion64<2>>(
        DType::FloatExpansion64 {
            limbs: NonZeroU32::new(2).unwrap(),
        },
        16,
    );
    check::<FloatExpansion<f64, 3>>(
        DType::FloatExpansion64 {
            limbs: NonZeroU32::new(3).unwrap(),
        },
        24,
    );
    check::<FloatExpansion64<4>>(
        DType::FloatExpansion64 {
            limbs: NonZeroU32::new(4).unwrap(),
        },
        32,
    );
    check::<FloatExpansion64<8>>(
        DType::FloatExpansion64 {
            limbs: NonZeroU32::new(8).unwrap(),
        },
        64,
    );
    check::<FloatExpansion64<16>>(
        DType::FloatExpansion64 {
            limbs: NonZeroU32::new(16).unwrap(),
        },
        128,
    );
    check::<FloatExpansion64<17>>(
        DType::FloatExpansion64 {
            limbs: NonZeroU32::new(17).unwrap(),
        },
        136,
    );
    check::<BigInteger<1>>(DType::BigInteger { limbs: NonZeroU32::MIN }, 4);
    check::<BigInteger<3>>(
        DType::BigInteger {
            limbs: NonZeroU32::new(3).unwrap(),
        },
        12,
    );
    check::<BigInteger<8>>(
        DType::BigInteger {
            limbs: NonZeroU32::new(8).unwrap(),
        },
        32,
    );
    check::<UBigInteger<1>>(DType::UBigInteger { limbs: NonZeroU32::MIN }, 4);
    check::<UBigInteger<3>>(
        DType::UBigInteger {
            limbs: NonZeroU32::new(3).unwrap(),
        },
        12,
    );
    check::<UBigInteger<128>>(
        DType::UBigInteger {
            limbs: NonZeroU32::new(128).unwrap(),
        },
        512,
    );
    check::<BigDecimal<1>>(DType::BigDecimal { limbs: NonZeroU32::MIN }, 8);
    check::<BigDecimal<2>>(
        DType::BigDecimal {
            limbs: NonZeroU32::new(2).unwrap(),
        },
        12,
    );
    check::<BigDecimal<3>>(
        DType::BigDecimal {
            limbs: NonZeroU32::new(3).unwrap(),
        },
        16,
    );
    check::<BigDecimal<128>>(
        DType::BigDecimal {
            limbs: NonZeroU32::new(128).unwrap(),
        },
        516,
    );
    assert_eq!(align_of::<FloatExpansion32<3>>(), align_of::<f32>());
    assert_eq!(align_of::<FloatExpansion64<8>>(), align_of::<f64>());
    assert_eq!(align_of::<BigInteger<3>>(), align_of::<u32>());
    assert_eq!(align_of::<UBigInteger<3>>(), align_of::<u32>());
    assert_eq!(align_of::<BigDecimal<3>>(), align_of::<i32>());
    assert_ne!(UBigInteger::<3>::DTYPE, BigInteger::<3>::DTYPE);
    assert_ne!(BigDecimal::<3>::DTYPE, BigInteger::<4>::DTYPE);
    let expansion = FloatExpansion64 { limbs: [0.0; 8] };
    let expansion32 = FloatExpansion32 { limbs: [0.0; 3] };
    let minus_one = BigInteger { limbs: [u32::MAX; 3] };
    let unsigned = UBigInteger { limbs: [u32::MAX; 3] };
    assert_eq!(
        Global::from(&expansion as *const FloatExpansion64<8>).dtype(),
        Some(FloatExpansion64::<8>::DTYPE)
    );
    assert_eq!(
        Global::from(&expansion32 as *const FloatExpansion32<3>).dtype(),
        Some(FloatExpansion32::<3>::DTYPE)
    );
    assert_eq!(
        Global::from(&minus_one as *const BigInteger<3>).dtype(),
        Some(BigInteger::<3>::DTYPE)
    );
    assert_eq!(
        Global::from(&unsigned as *const UBigInteger<3>).dtype(),
        Some(UBigInteger::<3>::DTYPE)
    );
    let decimal = BigDecimal::<3>::TEN;
    let wide_scale = BigDecimal::<3, i64>::TEN;
    assert_eq!(
        Global::from(&decimal as *const BigDecimal<3>).dtype(),
        Some(BigDecimal::<3>::DTYPE)
    );
    assert_eq!(Global::from(&wide_scale as *const BigDecimal<3, i64>).dtype(), None);
}

#[test]
fn composite_descriptor_sizes_do_not_overflow_the_limb_count() {
    for (largest, bits, extra) in [
        (DType::BigInteger { limbs: NonZeroU32::MAX }, 32u64, 0),
        (DType::UBigInteger { limbs: NonZeroU32::MAX }, 32, 0),
        (DType::FloatExpansion32 { limbs: NonZeroU32::MAX }, 32, 0),
        (DType::FloatExpansion64 { limbs: NonZeroU32::MAX }, 64, 0),
        (DType::BigDecimal { limbs: NonZeroU32::MAX }, 32, 1),
        (DType::ComplexDecimal { limbs: NonZeroU32::MAX }, 64, 1),
    ] {
        let words = u64::from(u32::MAX) + extra;
        assert_eq!(largest.bit_width(), bits * words);
        let bytes = usize::try_from(bits / 8 * words).ok();
        assert_eq!(largest.storage_bytes(1), bytes);
        if let Some(bytes) = bytes {
            assert_eq!(largest.size_in_bytes(), bytes);
        }
        assert_eq!(largest.storage_bytes(usize::MAX), None);
    }
    assert_eq!(
        DType::BigInteger {
            limbs: NonZeroU32::new(8).unwrap()
        }
        .storage_bytes(3),
        Some(96)
    );
    assert_eq!(
        DType::UBigInteger {
            limbs: NonZeroU32::new(8).unwrap()
        }
        .storage_bytes(3),
        Some(96)
    );
    assert_eq!(
        DType::BigDecimal {
            limbs: NonZeroU32::new(8).unwrap()
        }
        .storage_bytes(3),
        Some(108)
    );
}
