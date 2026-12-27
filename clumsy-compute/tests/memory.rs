#[path = "support/stack_memory.rs"]
mod stack_memory;
use clumsy_compute::{
    F16x2,
    Simd128,
    memory::{
        Global,
        Memory,
        MemoryValue,
        RelativeOffset,
    },
};
use stack_memory::Buffer;
#[repr(C, align(64))]
struct Aligned<T>(T);

#[test]
fn bitwise_equality_covers_stride_words_byte_tails_and_float_encodings() {
    use clumsy_compute::memory::bitwise_eq;
    assert!(bitwise_eq(&[1usize, 7, usize::MAX], &[1usize, 7, usize::MAX]));
    for at in 0..3 {
        let mut changed = [1usize, 7, usize::MAX];
        changed[at] ^= 1;
        assert!(!bitwise_eq(&[1usize, 7, usize::MAX], &changed));
    }
    let bytes = core::array::from_fn::<_, 25, _>(|i| i as u8);
    assert!(bitwise_eq(&bytes, &bytes));
    for at in 0..bytes.len() {
        let mut changed = bytes;
        changed[at] ^= 0x80;
        assert!(!bitwise_eq(&bytes, &changed));
    }
    assert!(bitwise_eq(&[0u8; 0], &[0u8; 0]));
    assert!(!bitwise_eq(&0.0f32, &-0.0f32));
    let nan = f32::from_bits(0x7fc1_2345);
    assert!(bitwise_eq(&nan, &nan));
    assert!(!bitwise_eq(&nan, &f32::from_bits(0x7fc1_2346)));
}

#[test]
fn relative_offset_multiplication_preserves_units_and_promotes_width() {
    use RelativeOffset::{
        Bytes,
        Bytes32,
        Elements,
        Elements32,
    };
    for (narrow, wide, narrow_product, wide_product) in [
        (Elements32(3), Elements(3), Elements32(12), Elements(12)),
        (Bytes32(3), Bytes(3), Bytes32(12), Bytes(12)),
    ] {
        assert_eq!(narrow * 4u32, narrow_product);
        assert_eq!(4u32 * narrow, narrow_product);
        assert_eq!(narrow * 4usize, wide_product);
        assert_eq!(4usize * narrow, wide_product);
        assert_eq!(wide * 4u32, wide_product);
        assert_eq!(4u32 * wide, wide_product);
        assert_eq!(wide * 4usize, wide_product);
        assert_eq!(4usize * wide, wide_product);
    }
    assert_eq!(Elements32(u32::MAX) * 2u32, Elements32(u32::MAX - 1));
    assert_eq!(Bytes32(u32::MAX) * 2u32, Bytes32(u32::MAX - 1));
    #[cfg(target_pointer_width = "64")]
    {
        let large = u32::MAX as usize;
        assert_eq!(Elements32(u32::MAX) * 2usize, Elements(large * 2));
        assert_eq!(Bytes32(u32::MAX) * 2usize, Bytes(large * 2));
        assert_eq!(Elements(large) * 2u32, Elements(large * 2));
        assert_eq!(Bytes(large) * 2u32, Bytes(large * 2));
        assert_eq!((large + 1) * Elements32(2), Elements((large + 1) * 2));
        assert_eq!((large + 1) * Bytes32(2), Bytes((large + 1) * 2));
    }
}

#[test]
fn offsets_consume_handles_and_cast_preserves_the_exact_address() {
    let input = Aligned([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let base = Global::from(&input.0);
    let p = base.offset_elements(1);
    assert_eq!(unsafe { Simd128::load(&p) }.into_buffer(), [2.0, 3.0, 4.0, 5.0]);
    let bytes = base.offset_elements(1).cast::<u8>();
    assert_eq!(unsafe { bytes.load::<u32>() }, 2.0f32.to_bits());
    let byte_first = base.cast::<u8>().offset_elements(1);
    let expected = input.0[0].to_ne_bytes()[1];
    assert_eq!(unsafe { byte_first.load::<u8>() }, expected);
    let handle_bytes = if cfg!(target_arch = "wasm32") {
        8
    } else {
        size_of::<usize>()
    };
    assert_eq!(size_of::<Global<f32>>(), handle_bytes);
}
#[test]
fn byte_offsets_preserve_typed_handles_without_preserving_alignment() {
    fn check<M: Memory<u32, Access: clumsy_compute::memory::Writable>>(base: M) {
        let pointer = base.as_ptr();
        assert!(base.is_aligned_by(4));
        unsafe {
            assert_eq!(base.offset_bytes(0).as_ptr(), pointer);
            assert_eq!(base.offset_bytes(4).as_ptr(), base.offset_elements(1).as_ptr());
            for offset in [
                RelativeOffset::Elements(1),
                RelativeOffset::Bytes(4),
                RelativeOffset::Elements32(1),
                RelativeOffset::Bytes32(4),
            ] {
                assert_eq!(base.offset_by(offset).as_ptr(), pointer.wrapping_add(1));
            }
            for offset in [RelativeOffset::Elements(1), RelativeOffset::Elements32(1)] {
                assert_eq!(
                    base.cast::<u8>().offset_by(offset).as_ptr(),
                    pointer.cast::<u8>().wrapping_add(1)
                );
            }
            let shifted: M = base.offset_by(RelativeOffset::Bytes(1));
            assert_eq!(shifted.as_ptr(), pointer.wrapping_byte_add(1));
            assert!(!shifted.is_aligned_by(4));
            shifted.store_unaligned(0x1234_5678u32);
            let readonly = base.read_only().offset_by(RelativeOffset::Bytes32(1));
            assert_eq!(readonly.as_ptr(), shifted.as_ptr());
            assert_eq!(readonly.load_unaligned::<u32>(), 0x1234_5678);
        }
    }
    let mut storage = Aligned([0u32; 4]);
    check(Global::from(&mut storage.0));
    check(storage.0.as_mut_ptr());
}
#[test]
fn raw_transfer_is_bit_preserving_at_every_supported_width() {
    fn check<V: MemoryValue>(value: V) {
        let input = Aligned(value);
        let mut output = Aligned(core::mem::MaybeUninit::<V>::uninit());
        let source = Global::from(&input.0 as *const V);
        let target = Global::from(output.0.as_mut_ptr());
        unsafe {
            target.store_aligned(source.load::<V>());
            let a = core::slice::from_raw_parts((&input.0 as *const V).cast::<u8>(), size_of::<V>());
            let b = core::slice::from_raw_parts(output.0.as_ptr().cast::<u8>(), size_of::<V>());
            assert_eq!(a, b);
        }
    }
    check(255u8);
    check(u16::MAX);
    check(u32::MAX);
    check(u64::MAX);
    check(u128::MAX);
    check(f32::from_bits(0x7f80_0001));
    check(f64::from_bits(0x8000_0000_0000_0000));
    check(F16x2::from_bits(0x8000_7c01));
    check([0xfeed_beefu32; 4]);
    check(Simd128::<F16x2>::splat_bits(F16x2::from_bits(0x8000_7c01)));
    check(clumsy_compute::FloatExpansion64 {
        limbs: [f64::from_bits(0x7ff8_0000_0000_0042), -0.0],
    });
    check(clumsy_compute::FloatExpansion32 {
        limbs: [f32::from_bits(0x7fc0_0042), -0.0, 1.0],
    });
    check(clumsy_compute::BigInteger { limbs: [u32::MAX; 4] });
    check(clumsy_compute::UBigInteger {
        limbs: [0x12345678, 0, u32::MAX],
    });
    {
        let decimal = clumsy_compute::BigDecimal::<2>::from_parts(
            clumsy_compute::BigInteger {
                limbs: [0x12345678, u32::MAX],
            },
            i32::MIN,
        );
        check(decimal);
        check(clumsy_compute::BigDecimal::<3>::from_parts(
            clumsy_compute::BigInteger::MIN,
            i32::MAX,
        ));
        let words = unsafe { Global::from(&decimal as *const clumsy_compute::BigDecimal<2>).load::<[u32; 3]>() };
        assert_eq!(words, [0x12345678, u32::MAX, i32::MIN as u32]);
    }
}

#[test]
fn synchronous_copy_chunks_exact_extents_and_large_values() {
    let input = Aligned(core::array::from_fn::<_, 320, _>(|i| (i * 37 + 11) as u8));
    for count in [
        0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255,
    ] {
        for (source_offset, destination_offset) in [
            (0, 0),
            (1, 1),
            (2, 6),
            (4, 12),
            (8, 24),
            (3, 5),
            (16, 48),
            (32, 64),
            (64, 64),
        ] {
            let mut output = Aligned([0xa5u8; 320]);
            let mut expected = output.0;
            expected[destination_offset..destination_offset + count]
                .copy_from_slice(&input.0[source_offset..source_offset + count]);
            unsafe {
                Global::from(&input.0)
                    .offset_elements(source_offset)
                    .copy_to(&Global::from(&mut output.0).offset_elements(destination_offset), count);
            }
            assert_eq!(
                output.0, expected,
                "{count} bytes at {source_offset}/{destination_offset}"
            );
        }
    }
    // Build representations in heap byte storage, without constructing a large T.
    type Large = clumsy_compute::BigDecimal<4096>;
    let bytes = 2 * size_of::<Large>();
    let source = (0..bytes + 64).map(|i| (i * 53 + 17) as u8).collect::<Vec<_>>();
    let mut output = vec![0xa5u8; bytes + 64];
    for count in [0, 1, 2] {
        output.fill(0xa5);
        unsafe {
            Memory::copy_to(
                &source.as_ptr().add(3).cast::<Large>(),
                &output.as_mut_ptr().add(5).cast::<Large>(),
                count,
            );
        }
        assert_eq!(&output[..5], &[0xa5; 5]);
        assert_eq!(
            &output[5..5 + count * size_of::<Large>()],
            &source[3..3 + count * size_of::<Large>()]
        );
        assert!(output[5 + count * size_of::<Large>()..].iter().all(|&v| v == 0xa5));
    }
    unsafe {
        Global::<Large>::new(core::ptr::null()).copy_to(&Global::new_mut(core::ptr::null_mut()), 0);
    }
    assert!(
        std::panic::catch_unwind(|| unsafe {
            Global::<Large>::new(core::ptr::null()).copy_to(&Global::new_mut(core::ptr::null_mut()), usize::MAX);
        })
        .is_err()
    );
}

mod scratch {
    use super::*;
    use clumsy_compute::{
        Simd256,
        Simd512,
        memory::CpAsync,
    };
    fn fails(f: impl FnOnce()) {
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err());
    }
    #[test]
    fn copied_handles_share_caller_owned_stack_storage() {
        let mut storage = Buffer::<u32, 32>::new();
        let base = storage.memory();
        let writer = base.offset_elements(4);
        let reader = base.cast::<u8>().offset_elements(16);
        unsafe {
            writer.store([1u32, 2, 3, 4]);
        }
        assert_eq!(unsafe { reader.load::<[u32; 4]>() }, [1, 2, 3, 4]);
        let mut cursor = reader.cast::<u32>();
        for value in 1..=4 {
            assert_eq!(unsafe { cursor.load::<u32>() }, value);
            cursor = cursor.offset_elements(1);
        }
        fn copy_handle<M: Memory<u32>>(value: M) -> (M, M) {
            (value, value)
        }
        let (first, second) = copy_handle(base);
        assert_eq!(first.as_ptr(), second.as_ptr());
    }
    #[test]
    fn synchronous_copy_preserves_stack_element_units() {
        type Large = clumsy_compute::BigDecimal<4096>;
        let bytes = 2 * size_of::<Large>();
        let input = (0..bytes).map(|i| (i * 13 + 7) as u8).collect::<Vec<_>>();
        let mut storage = Buffer::<Large, 2>::new();
        let scratch = storage.memory();
        let mut output = vec![0xa5u8; bytes + 16];
        unsafe {
            Global::from(input.as_ptr().cast::<Large>()).copy_to(&scratch, 2);
            scratch
                .offset_elements(1)
                .copy_to(&Global::from(output.as_mut_ptr().add(4).cast::<Large>()), 1);
        }
        assert_eq!(&output[4..4 + size_of::<Large>()], &input[size_of::<Large>()..]);
        assert!(
            output[..4]
                .iter()
                .chain(&output[4 + size_of::<Large>()..])
                .all(|&v| v == 0xa5)
        );
    }
    #[test]
    fn all_packet_widths_use_the_same_allocation() {
        let mut storage = Buffer::<u32, 16>::new();
        let scratch = storage.memory();
        let p = Simd512::<u32>::from_buffer(core::array::from_fn(|i| i as u32));
        unsafe {
            p.store_aligned(&scratch);
        }
        assert_eq!(
            unsafe { Simd128::load(&scratch.offset_elements(4)) }.into_buffer(),
            [4, 5, 6, 7]
        );
        assert_eq!(
            unsafe { Simd256::load(&scratch.offset_elements(8)) }.into_buffer(),
            [8, 9, 10, 11, 12, 13, 14, 15]
        );
        assert_eq!(unsafe { Simd512::load(&scratch) }.into_buffer(), p.into_buffer());
    }
    #[test]
    fn exact_copy_zero_fill_guards_and_empty_ranges() {
        let input = Aligned(core::array::from_fn::<_, 128, _>(|i| (i * 13 + 7) as u8));
        let source = Global::from(&input.0);
        for bytes in [4, 8, 12, 16, 20, 28, 32, 48, 64] {
            for valid in 0..=bytes {
                let mut storage = Buffer::<u8, 96>::new();
                let scratch = storage.memory();
                for i in 0..96 {
                    unsafe {
                        scratch.set(i, 0xa5u8);
                    }
                }
                let dst = scratch.offset_elements(16);
                unsafe {
                    source.cp_async_zfill(&dst, bytes, valid);
                }
                // Copy has completed before any wait, not a deferred CPU queue.
                for i in 0..96 {
                    let expected = if (16..16 + valid).contains(&i) {
                        input.0[i - 16]
                    } else if (16..16 + bytes).contains(&i) {
                        0
                    } else {
                        0xa5
                    };
                    assert_eq!(unsafe { scratch.get(i) }, expected);
                }
                unsafe {
                    CpAsync::commit_group().wait();
                    CpAsync::wait_group::<2>();
                    CpAsync::wait_all();
                }
            }
        }
        let mut storage = Buffer::<u8, 32>::new();
        let scratch = storage.memory();
        let absent = Global::from(core::ptr::null::<u8>()).offset_elements(usize::MAX);
        unsafe {
            absent.cp_async_zfill(&scratch, 32, 0);
            absent.cp_async(&scratch.offset_elements(32), 0);
        }
        assert_eq!(unsafe { scratch.load::<[u8; 32]>() }, [0; 32]);
        fails(|| unsafe {
            source.cp_async(&scratch, 3);
        });
        fails(|| unsafe {
            source.cp_async_zfill(&scratch, 4, 5);
        });
        fails(|| unsafe {
            source.offset_elements(1).cp_async(&scratch, 16);
        });
        fails(|| unsafe {
            source.cp_async(&scratch.offset_elements(1), 16);
        });
    }
    #[test]
    fn stack_scratch_reuse_and_element_copy_counts() {
        let mut storage = Buffer::<f32, 16>::new();
        let scratch = storage.memory();
        let input = Aligned(core::array::from_fn::<_, 16, _>(|i| i as f32));
        let source = Global::from(&input.0);
        for phase in 0..4 {
            unsafe {
                source.offset_elements(phase * 4).cp_async(&scratch, 4);
                CpAsync::commit_group().wait();
            }
            let p = unsafe { Simd128::load(&scratch) };
            assert_eq!(p.into_buffer(), core::array::from_fn(|i| (phase * 4 + i) as f32));
        }
        let mut empty_storage = Buffer::<u32, 0>::new();
        let empty = empty_storage.memory();
        unsafe {
            source.cp_async(&empty.cast::<f32>(), 0);
        }
    }
}

#[test]
fn get_and_set_take_element_counts_or_explicit_byte_offsets() {
    let mut values = [1u32, 2, 3, 4];
    let memory = Global::from(&mut values);
    unsafe {
        memory.set(3, 40);
        memory.set(0, 10);
        assert_eq!(memory.get(0), 10);
        assert_eq!(memory.get(3), 40);
        assert_eq!(memory.get(RelativeOffset::Bytes(4)), 2);
        memory.set(RelativeOffset::Bytes32(8), 30);
        assert_eq!(memory.get(2), 30);
        let count: usize = 1;
        let shifted = memory.offset_elements(count);
        assert_eq!(shifted.get(0), 2);
        assert_eq!(memory.get(count), 2);
    }
    assert_eq!(values, [10, 2, 30, 40]);
    assert_eq!(RelativeOffset::from(5usize), RelativeOffset::Elements(5));
}
