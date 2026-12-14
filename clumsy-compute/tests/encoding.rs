#[cfg(feature = "alloc")]
#[path = "support/stack_memory.rs"]
mod stack_memory;
use clumsy_compute::{
    Block,
    DenseBlock,
    F16,
    F16x2,
    Simd128,
    encoding::{
        BlockError,
        BlockRef,
        BlockSlice,
        Decode,
        Encode,
        Q8_0,
        empty,
    },
    memory::{
        Global,
        Memory,
    },
};
#[cfg(feature = "alloc")]
use stack_memory::Buffer;
#[path = "common/lookup_block.rs"]
mod lookup;
use lookup::{
    LookupBlock,
    LookupParameters,
};

fn reference(values: [f32; 32]) -> Q8_0 {
    let step = values.into_iter().map(f32::abs).fold(0., f32::max) / 127.;
    let scale = F16::from_f32(step);
    let inverse = if scale == F16::ZERO { 0. } else { step.recip() };
    Q8_0 {
        scale,
        codes: values.map(|x| (x * inverse).round() as i8),
    }
}
fn bytes(value: Q8_0) -> [u8; size_of::<Q8_0>()] {
    let mut bytes = [0; size_of::<Q8_0>()];
    bytes[..2].copy_from_slice(&value.scale.to_bits().to_le_bytes());
    bytes[2..].copy_from_slice(&value.codes.map(|code| code as u8));
    bytes
}
fn decoded(value: &Q8_0, index: usize) -> f32 {
    value.scale.to_f32() * f32::from(value.codes[index])
}

#[test]
fn q8_mapping_matches_reference_and_calls_once() {
    for seed in 0..37 {
        let values = core::array::from_fn(|i| ((i * 17 + seed * 3) % 255) as f32 - 127.0);
        let original = reference(values);
        let mut scratch = [F16::ZERO; 32];
        let mut calls = 0;
        let result = unsafe {
            original.map_with::<F16>(&empty(), &Global::new_mut(&raw mut scratch), |x| {
                let i = calls;
                calls += 1;
                x * F16::from_f32(0.5) + F16::from_f32((i % 3) as f32)
            })
        }
        .unwrap();
        let expected = core::array::from_fn(|i| {
            let x = F16::from_f32(decoded(&original, i));
            (x * F16::from_f32(0.5) + F16::from_f32((i % 3) as f32)).to_f32()
        });
        assert_eq!(calls, 32);
        assert_eq!(bytes(result), bytes(reference(expected)));
        assert_eq!(size_of::<<Q8_0 as Encode<F16>>::Scratch>(), 64);
        assert_eq!(size_of::<<Q8_0 as Encode<f32>>::Scratch>(), 128);
    }
}

#[test]
fn q8_memory_io_is_byte_exact_and_allows_exact_in_place() {
    let original = reference(core::array::from_fn(|i| i as f32 - 16.0));
    const N: usize = size_of::<Q8_0>();
    // Exercise byte-backed host memory without constructing a typed Rust reference.
    let mut source = [0xa5u8; 1 + N + 2];
    source[1..1 + N].copy_from_slice(&bytes(original));
    let initial = source;
    let mut scratch = [0.0f32; 32];
    let mut output = [0x5au8; 3 + N + 2];
    let memory = Global::from(&mut source).offset_elements(1).cast::<Q8_0>();
    let view = BlockRef::new(memory, empty());
    let destination = Global::from(&mut output).offset_elements(3).cast::<Q8_0>();
    unsafe {
        view.map_into::<f32>(&Global::new_mut(&raw mut scratch), &destination, |x| x * 0.5)
            .unwrap();
    }
    let expected = bytes(reference(core::array::from_fn(|i| decoded(&original, i) * 0.5)));
    assert_eq!(&output[3..3 + N], &expected);
    assert_eq!(&output[..3], &[0x5a; 3]);
    assert_eq!(&output[3 + N..], &[0x5a; 2]);
    assert_eq!(source, initial);
    unsafe {
        view.map_into::<f32>(&Global::new_mut(&raw mut scratch), &memory, |x| x * 0.5)
            .unwrap();
    }
    assert_eq!(&source[1..1 + N], &expected);
    assert_eq!(source[0], 0xa5);
    assert_eq!(&source[1 + N..], &[0xa5; 2]);
    assert!(unsafe { view.get::<f32>(32) }.is_none());
    let mut expanded = [F16::from_bits(0x3555); 34];
    unsafe {
        view.decode_map_into::<F16>(&Global::from(&mut expanded).offset_elements(1), |x| {
            x * F16::from_f32(0.5)
        });
    }
    assert_eq!(expanded[0].to_bits(), 0x3555);
    assert_eq!(expanded[33].to_bits(), 0x3555);
    for i in 0..32 {
        assert_eq!(
            expanded[i + 1],
            unsafe { view.get::<F16>(i) }.unwrap() * F16::from_f32(0.5)
        );
    }
}

#[test]
fn dense_value_and_memory_paths_preserve_the_selected_item_view() {
    fn twice<B: DenseBlock<Element = f32>>(x: B) -> B {
        x.map(|x| x + x)
    }
    assert_eq!(twice(Simd128::splat(2.0)).into_buffer(), [4.0; 4]);
    let pair = F16x2::from_lanes([F16::ONE, F16::from_f32(2.0)]);
    let packed = Simd128::splat(pair);
    let mut out = packed;
    let mut count = 0;
    unsafe {
        packed
            .as_block()
            .map_into::<F16x2>(&empty(), &Global::new_mut(&raw mut out), |x| {
                count += 1;
                x + x
            })
            .unwrap();
    }
    assert_eq!(count, 4);
    assert_eq!(out.into_buffer().map(F16x2::to_bits), [(pair + pair).to_bits(); 4]);
    count = 0;
    unsafe {
        packed
            .as_block()
            .map_into::<F16>(&empty(), &Global::new_mut(&raw mut out), |x| {
                count += 1;
                x + x
            })
            .unwrap();
    }
    assert_eq!(count, 8);
    assert_eq!(out.into_buffer().map(F16x2::to_bits), [(pair + pair).to_bits(); 4]);
    assert_eq!(<Simd128<F16x2> as Decode<F16>>::ITEMS, 8);
    assert_eq!(<Simd128<F16x2> as Decode<F16x2>>::ITEMS, 4);
    let block = packed.as_block();
    assert_eq!(unsafe { block.get::<F16x2>(1) }.unwrap().to_bits(), pair.to_bits());
    assert_eq!(unsafe { block.get::<F16>(1) }, Some(F16::from_f32(2.0)));
    assert_eq!(size_of::<<Simd128<f32> as Encode<f32>>::Scratch>(), 0);
}

fn lookup_storage() -> [u32; 21] {
    let mut storage = [0xa5a5a5a5u32; 21];
    let memory = Global::from(&mut storage).cast::<u8>();
    for i in 0..16 {
        unsafe {
            memory
                .offset_elements(i * 2)
                .store_unaligned(F16::from_f32(i as f32 - 8.0));
        }
    }
    for i in 0..48 {
        unsafe {
            memory.set(36 + i, (i % 16) as u8);
        }
    }
    storage
}
#[test]
fn fixed_byte_header_survives_subviews_and_payload_mapping() {
    let mut storage = lookup_storage();
    let initial = storage;
    let memory = Global::from(&mut storage).cast::<LookupBlock>();
    let blocks = BlockSlice::new(memory, size_of_val(&storage)).unwrap();
    assert_eq!(blocks.len(), 2);
    assert_eq!(LookupBlock::HEADER_BYTES, 36);
    assert_eq!(
        clumsy_compute::encoding::traversal::encoded_bytes::<LookupBlock, F16>(48).unwrap(),
        84
    );
    assert_eq!(size_of::<LookupParameters>(), 32);
    let second = blocks.slice(1..2).unwrap();
    let bound = second.block(0).unwrap();
    assert_eq!(unsafe { bound.get::<F16>(0) }.unwrap(), F16::from_f32(0.0));
    let mut scratch = [F16::ZERO; 24];
    let mut calls = 0;
    unsafe {
        bound
            .map_into::<F16>(
                &Global::new_mut(&raw mut scratch),
                &memory.cast::<u8>().offset_elements(60).cast::<LookupBlock>(),
                |x| {
                    calls += 1;
                    x + F16::ONE
                },
            )
            .unwrap();
    }
    assert_eq!(calls, 24);
    assert_eq!(&storage[..15], &initial[..15]);
    for i in 0..24 {
        let code = unsafe { memory.cast::<u8>().get(60 + i) };
        assert_eq!(code, (((24 + i) % 16) + 1).min(15) as u8);
    }
    assert!(blocks.block(2).is_none());
    assert!(blocks.slice(blocks.len()..1).is_err());
    assert!(blocks.slice(0..3).is_err());
    assert!(blocks.slice(2..2).unwrap().is_empty());
}

#[test]
fn geometry_and_encoder_errors_are_explicit() {
    let mut storage = lookup_storage();
    let memory = Global::from(&mut storage).cast::<LookupBlock>();
    assert!(matches!(BlockSlice::new(memory, 35), Err(BlockError::Length)));
    assert!(matches!(BlockSlice::new(memory, 37), Err(BlockError::Length)));
    assert!(matches!(BlockSlice::new(memory, usize::MAX), Err(BlockError::Overflow)));
    assert!(matches!(
        BlockSlice::new(memory.cast::<u8>().offset_elements(1).cast::<LookupBlock>(), 60),
        Err(BlockError::HeaderAlignment)
    ));
    assert!(BlockSlice::new(memory, 36).unwrap().is_empty());
    #[repr(C)]
    struct TooSmall([u8; 2]);
    impl Block for TooSmall {
        type Parameter = [u32; 2];
        const HEADER_BYTES: usize = 2;
    }
    assert!(matches!(
        BlockSlice::new(memory.cast::<TooSmall>(), 96),
        Err(BlockError::HeaderSize)
    ));
    #[repr(C)]
    struct Misaligned(u32);
    impl Block for Misaligned {
        type Parameter = ();
        const HEADER_BYTES: usize = 1;
    }
    assert!(matches!(
        BlockSlice::new(memory.cast::<Misaligned>(), 5),
        Err(BlockError::PayloadAlignment)
    ));
    assert!(matches!(
        BlockSlice::new(memory.cast::<u8>().offset_elements(1).cast::<Q8_0>(), size_of::<Q8_0>()),
        Err(BlockError::PayloadAlignment)
    ));
    let original = reference([1.0; 32]);
    let mut scratch = [0.0f32; 32];
    let mut output = original;
    for (value, error) in [
        (f32::NAN, BlockError::NonFinite),
        (f32::INFINITY, BlockError::NonFinite),
        (f32::MAX, BlockError::Scale),
    ] {
        let mut calls = 0;
        let result = unsafe {
            original.as_block().map_into::<f32>(
                &Global::new_mut(&raw mut scratch),
                &Global::new_mut(&raw mut output),
                |_| {
                    calls += 1;
                    value
                },
            )
        };
        assert_eq!(result, Err(error));
        assert_eq!(calls, 32);
        assert_eq!(bytes(output), bytes(original));
    }
    let mut zero = original;
    unsafe {
        <Q8_0 as Encode<f32>>::encode_into(&empty(), &Global::from(&[0.0; 32]), &Global::new_mut(&raw mut zero))
            .unwrap();
    }
    assert_eq!(bytes(zero), [0; size_of::<Q8_0>()]);
}

#[cfg(feature = "alloc")]
#[test]
fn caller_scratch_and_output_use_stack_memory() {
    let original = reference(core::array::from_fn(|i| i as f32));
    let mut scratch_storage = Buffer::<[F16; 32], 1>::new();
    let scratch = scratch_storage.memory();
    let mut encoded_storage = Buffer::<Q8_0, 1>::new();
    let encoded = encoded_storage.memory();
    unsafe {
        original
            .as_block()
            .map_into::<F16>(&scratch, &encoded, |x| x * F16::from_f32(0.5))
            .unwrap();
    }
    let mut decoded_storage = Buffer::<F16, 32>::new();
    let decoded = decoded_storage.memory();
    let view = BlockRef::new(encoded, empty());
    unsafe {
        view.decode_into(&decoded);
    }
    for i in 0..32 {
        assert_eq!(unsafe { decoded.get(i) }, unsafe { view.get::<F16>(i) }.unwrap());
    }
    // Dense mapping performs no workspace IO, even with empty stack storage.
    let mut none_storage = Buffer::<(), 0>::new();
    let none = none_storage.memory();
    let packet = Simd128::splat(3u32);
    let mut output = packet;
    unsafe {
        packet
            .as_block()
            .map_into::<u32>(&none, &Global::new_mut(&raw mut output), |x| x + 1)
            .unwrap();
    }
    assert_eq!(output.into_buffer(), [4; 4]);
}

#[test]
fn q8_native_rounding_keeps_reference_codes_at_halfway_boundaries() {
    for maximum in [1.0f32, 17.0, 127.0, 0.015625, 8192.0] {
        for i in -126..=126 {
            let tie = (i as f32 + 0.5) * (maximum / 127.0);
            let mut values = [0.0f32; 32];
            values[0] = maximum;
            values[1] = tie.next_down();
            values[2] = tie;
            values[3] = tie.next_up();
            let want = reference(values);
            const N: usize = size_of::<Q8_0>();
            let mut storage = [0xa5u8; 16 + N];
            // Every base residue is exercised, including unaligned packed-code storage.
            for offset in 0..16 {
                storage.fill(0xa5);
                let output = Global::from(&mut storage).offset_elements(offset).cast::<Q8_0>();
                unsafe {
                    <Q8_0 as Encode<f32>>::encode_into(&empty(), &Global::from(&values), &output).unwrap();
                }
                assert_eq!(&storage[offset..offset + N], &bytes(want));
                assert!(
                    storage[..offset]
                        .iter()
                        .chain(&storage[offset + N..])
                        .all(|x| *x == 0xa5)
                );
            }
        }
    }
}
