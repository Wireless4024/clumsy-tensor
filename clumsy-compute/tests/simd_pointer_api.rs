//! Packet inference through typed Memory handles, including native pointers.
use clumsy_compute::{
    ActiveSimd,
    F4E2M1FN,
    F16x2,
    Simd128,
    Simd256,
    Simd512,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadOnly,
        ReadWrite,
    },
};
#[repr(C, align(64))]
struct Aligned<T>(T);

#[test]
fn packet_signatures_accept_typed_memory_and_memory_selects_transfer_value() {
    macro_rules! check {
        ($p:ident) => {
            let _: unsafe fn(&Global<F16x2>) -> $p<F16x2> = $p::load;
            let _: unsafe fn(&Global<F16x2>) -> $p<F16x2> = $p::load_aligned;
            let _: unsafe fn(&Global<F16x2>) -> $p<F16x2> = $p::load_unaligned;
            let _: unsafe fn($p<F16x2>, &Global<F16x2, ReadWrite>) = $p::store;
            let _: unsafe fn(&Global<u8, ReadOnly>) -> $p<F16x2> = Global::load;
            let _: unsafe fn(&*const F16x2) -> $p<F16x2> = $p::load;
            let _: unsafe fn(&*const F16x2) -> $p<F16x2> = $p::load_aligned;
            let _: unsafe fn(&*const F16x2) -> $p<F16x2> = $p::load_unaligned;
            let _: unsafe fn($p<F16x2>, &*mut F16x2) = $p::store;
        };
    }
    check!(Simd128);
    check!(Simd256);
    check!(Simd512);
}
#[test]
fn typed_handles_infer_stored_elements_and_active_width() {
    macro_rules! check {
        ($p:ident,$n:literal) => {
            let input = Aligned(core::array::from_fn::<_, $n, _>(|i| i as f32 + 0.5));
            let mut output = Aligned([0.0f32; $n]);
            let source = Global::from(&input.0);
            let target = Global::from(&mut output.0);
            let packet = unsafe { $p::load(&source) };
            assert_eq!(packet.into_buffer(), input.0);
            unsafe {
                packet.store(&target);
            }
            assert_eq!(output.0, input.0);
            unsafe {
                $p::load_aligned(&source).store_aligned(&target);
            }
            let pointer = input.0.as_ptr();
            let output_pointer = output.0.as_mut_ptr();
            unsafe {
                $p::load(&pointer).store(&output_pointer);
            }
            assert_eq!(output.0, input.0);
            let pairs = Aligned([F16x2::from_bits(0x4000_3c00); $n]);
            let packet = unsafe { $p::load_unaligned(&Global::from(&pairs.0)) };
            assert_eq!(packet.into_buffer().map(F16x2::to_bits), [0x4000_3c00; $n]);
        };
    }
    check!(Simd128, 4);
    check!(Simd256, 8);
    check!(Simd512, 16);
    let input = Aligned([F16x2::from_bits(0x8000_7e01); 16]);
    let packet = unsafe { ActiveSimd::load(&Global::from(&input.0)) };
    assert!(packet.into_buffer().iter().all(|x| x.to_bits() == 0x8000_7e01));
}
#[test]
fn generic_memory_and_packet_facade_agree_in_every_mode() {
    unsafe fn transfer<V: MemoryValue>(source: &Global<u8>, target: &Global<u8, ReadWrite>, mode: u8) {
        let v: V = match mode {
            0 => source.load(),
            1 => source.load_aligned(),
            _ => source.load_unaligned(),
        };
        match mode {
            0 => target.store(v),
            1 => target.store_aligned(v),
            _ => target.store_unaligned(v),
        }
    }
    macro_rules! check {
        ($p:ident,$n:literal) => {
            let input = Aligned(core::array::from_fn::<_, $n, _>(|i| {
                F16x2::from_bits((i as u32).wrapping_mul(0x1234_5679))
            }));
            let mut output = Aligned([F16x2::from_bits(0); $n]);
            for mode in 0..3 {
                unsafe {
                    transfer::<$p<F16x2>>(
                        &Global::from(&input.0).cast(),
                        &Global::from(&mut output.0).cast(),
                        mode,
                    );
                }
                assert_eq!(output.0.map(F16x2::to_bits), input.0.map(F16x2::to_bits));
            }
        };
    }
    check!(Simd128, 4);
    check!(Simd256, 8);
    check!(Simd512, 16);
}
#[test]
fn byte_view_reinterpret_returns_reference_safe_owned_storage() {
    macro_rules! check {
        ($p:ident,$bytes:literal) => {
            let input = Aligned(core::array::from_fn::<_, 192, _>(|i| (i * 37 + 11) as u8));
            for offset in 0..64 {
                let source = Global::from(&input.0).offset_elements(offset);
                let packet = unsafe { $p::load_unaligned(&source) }.reinterpret::<F16x2>();
                let values = packet.into_buffer();
                let first: &F16x2 = &values[0];
                assert_eq!(
                    first.to_bits(),
                    u32::from_ne_bytes(input.0[offset..offset + 4].try_into().unwrap())
                );
                for (i, v) in values.iter().enumerate() {
                    assert_eq!(
                        v.to_bits(),
                        u32::from_ne_bytes(input.0[offset + i * 4..offset + i * 4 + 4].try_into().unwrap())
                    );
                }
                let typed = unsafe { $p::load_unaligned(&source.clone().cast::<F16x2>()) };
                assert_eq!(typed.into_words(), packet.into_words());
                assert_eq!(unsafe { $p::load(&source) }.into_words(), packet.into_words());
                let mut output = Aligned([165u8; 192]);
                unsafe {
                    packet
                        .reinterpret::<u8>()
                        .store_unaligned(&Global::from(&mut output.0).offset_elements(offset));
                }
                assert_eq!(
                    &output.0[offset..offset + $bytes],
                    &input.0[offset..offset + $bytes]
                );
                assert!(
                    output.0[..offset]
                        .iter()
                        .chain(&output.0[offset + $bytes..])
                        .all(|&v| v == 165)
                );
            }
            let input = vec![0u8; $bytes + 1].into_boxed_slice();
            let packet =
                unsafe { $p::load_unaligned(&Global::from(&input[..]).offset_elements(1)) }.reinterpret::<F16x2>();
            assert!(packet.into_buffer().iter().all(|v| v.to_bits() == 0));
        };
    }
    check!(Simd128, 16);
    check!(Simd256, 32);
    check!(Simd512, 64);
}
#[test]
fn element_aligned_storage_need_not_be_vector_aligned_on_cpu() {
    #[repr(C, align(64))]
    struct Input {
        prefix: u32,
        values: [f32; 16],
    }
    let input = Input {
        prefix: 0,
        values: [3.5; 16],
    };
    assert_eq!(input.values.as_ptr() as usize % 64, 4);
    let first: &f32 = &input.values[0];
    assert_eq!(*first, 3.5);
    let packet = unsafe { Simd512::load_unaligned(&Global::from(&input.values)) };
    assert_eq!(packet.into_buffer(), input.values);
}
#[test]
fn canonical_fp4_still_has_typed_and_explicit_byte_memory_access() {
    let input = Aligned(core::array::from_fn::<_, 16, _>(|i| F4E2M1FN::from_bits(i as u8)));
    let source = Global::from(&input.0);
    let typed = unsafe { Simd128::load(&source) };
    let bytes: Simd128<F4E2M1FN> = unsafe { source.cast::<u8>().load() };
    assert_eq!(typed.into_words(), bytes.into_words());
    assert_eq!(
        typed.into_buffer().map(F4E2M1FN::to_bits),
        input.0.map(F4E2M1FN::to_bits)
    );
}
