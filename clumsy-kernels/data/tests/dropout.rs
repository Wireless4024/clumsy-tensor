use clumsy_compute::{
    BF16,
    Cast,
    F16,
    memory::Global,
    rng,
};
use clumsy_kernels_data::dropout::{
    DropoutArgs,
    DropoutKernel,
};

#[repr(align(16))]
struct Aligned<T>([T; 1040]);

#[test]
fn shader_dropout_packet_keeps_full_width_cutoff_and_bounded_views() {
    use clumsy_compute::shader_arg::ShaderArg;

    macro_rules! dtype {
        ($ty:ty) => {{
            type Packet = DropoutArgs<$ty, f32>;
            let form = <$ty>::KERNEL.shader_form().expect("dropout shader packet form");
            assert_eq!(form.views(), 2);
            for cutoff in [0, u32::MAX as u64, 1u64 << 32] {
                let mut packet = Packet {
                    source: Global::new(core::ptr::without_provenance(16)),
                    output: Global::new_mut(core::ptr::without_provenance_mut(32)),
                    len: 17,
                    seed: u64::MAX,
                    stream: 0x1234_5678_9abc_def0,
                    offset: u64::MAX - 16,
                    cutoff,
                    scale: 1.,
                };
                let admit = <$ty>::KERNEL.admission().expect("dropout admission");
                assert_eq!(admit(&packet).unwrap(), 5);
                packet.cutoff = (1u64 << 32) + 1;
                assert!(admit(&packet).is_err());
                packet.cutoff = cutoff;
                let mut bytes = vec![0; size_of::<Packet>().next_multiple_of(4)];
                packet.encode(bytes.as_mut_slice(), 0);
                assert!(form.decodes(&bytes), "cutoff={cutoff}");
                for (at, value) in [
                    (core::mem::offset_of!(Packet, seed), packet.seed),
                    (core::mem::offset_of!(Packet, stream), packet.stream),
                    (core::mem::offset_of!(Packet, offset), packet.offset),
                    (core::mem::offset_of!(Packet, cutoff), cutoff),
                ] {
                    assert_eq!(&bytes[at..at + 8], &value.to_le_bytes());
                }
                let len = core::mem::offset_of!(Packet, len);
                bytes[len..len + 8].copy_from_slice(&(1u64 << 32).to_le_bytes());
                assert!(!form.decodes(&bytes), "length keeps the bounded shader form");
                bytes[len..len + 8].copy_from_slice(&17u64.to_le_bytes());
                for field in [
                    core::mem::offset_of!(Packet, source),
                    core::mem::offset_of!(Packet, output),
                ] {
                    let mut invalid = bytes.clone();
                    invalid[field..field + 8].copy_from_slice(&(1u64 << 31).to_le_bytes());
                    assert!(!form.decodes(&invalid), "view offset exceeds the donor's signed bound");
                }
            }
        }};
    }
    dtype!(f32);
    dtype!(F16);
    dtype!(BF16);
}

#[test]
fn dropout_packets_preserve_masks_rounding_guards_and_partitions() {
    macro_rules! check {
        ($ty:ty, $work:ty) => {{
            let guard: $ty = (37 as $work).conv();
            for len in [0usize, 1, 3, 4, 7, 8, 15, 16, 256, 257, 1024] {
                for offset in [
                    0u64,
                    1,
                    3,
                    4,
                    4 * u32::MAX as u64 - 3,
                    u64::MAX - len.saturating_sub(1) as u64,
                ] {
                    for physical in 0..4 {
                        for cutoff in [0u64, 1, 1 << 31, u32::MAX as u64, 1 << 32] {
                            let mut input = Aligned([guard; 1040]);
                            let mut whole = Aligned([guard; 1040]);
                            let mut split = Aligned([guard; 1040]);
                            let origin = 4 + physical;
                            for i in 0..len {
                                let value = match i % 19 {
                                    0 => -0.0,
                                    1 => <$work>::NAN,
                                    2 => <$work>::INFINITY,
                                    3 => <$work>::NEG_INFINITY,
                                    _ => (i % 31) as $work / 8. - 2.,
                                };
                                input.0[origin + i] = value.conv();
                            }
                            let scale = 1.75 as $work;
                            let fill = |output: *mut $ty, begin: usize, length: usize| unsafe {
                                <$ty>::KERNEL.dispatch(DropoutArgs {
                                    source: Global::new(if cutoff == 1 << 32 {
                                        core::ptr::null()
                                    } else {
                                        input.0.as_ptr().add(origin + begin)
                                    }),
                                    output: Global::new_mut(output),
                                    len: length as u64,
                                    seed: 73,
                                    stream: 0x10000000b,
                                    offset: offset + begin as u64,
                                    cutoff,
                                    scale,
                                });
                            };
                            unsafe {
                                fill(whole.0.as_mut_ptr().add(origin), 0, len);
                                let first = len.min(7);
                                fill(split.0.as_mut_ptr().add(origin), 0, first);
                                if first < len {
                                    fill(split.0.as_mut_ptr().add(origin + first), first, len - first);
                                }
                            }
                            for i in 0..1040 {
                                let expected: $ty = if (origin..origin + len).contains(&i) {
                                    let logical = offset + (i - origin) as u64;
                                    let word = rng::block(73, 0x10000000b, logical / 4)[(logical % 4) as usize];
                                    if word as u64 >= cutoff {
                                        (input.0[i].conv::<$work>() * scale).conv()
                                    } else {
                                        (0 as $work).conv()
                                    }
                                } else {
                                    guard
                                };
                                assert_eq!(
                                    whole.0[i].to_bits(),
                                    expected.to_bits(),
                                    "{} len={len} offset={offset} physical={physical} cutoff={cutoff} i={i}",
                                    stringify!($ty)
                                );
                                assert_eq!(split.0[i].to_bits(), whole.0[i].to_bits());
                            }
                        }
                    }
                }
            }
        }};
    }
    check!(f32, f32);
    check!(f64, f64);
    check!(F16, f32);
    check!(BF16, f32);
}

#[test]
fn backward_projects_only_source_addresses_and_adds_discarded_zero() {
    use clumsy_compute::element::packet::{
        Axes,
        Dividers,
    };
    use clumsy_kernels_data::dropout::backward::{
        BackwardArgs,
        BackwardKernel,
    };

    let source = [3., f64::NAN, 5., f64::NAN, 7., f64::NAN, 9.];
    let axes = Axes::inline(&[3, 4], [&[0, 2]], Dividers::CountAndSpans);
    for (offset, cutoff) in [(4, 1 << 31), (7, 1 << 31), (0, 1 << 32)] {
        let mut output = Aligned([37f64; 1040]);
        output.0[4..16].fill(-0.);
        let replay = DropoutArgs {
            source: Global::new(if cutoff == 1 << 32 {
                core::ptr::null()
            } else {
                source.as_ptr()
            }),
            output: Global::new_mut(output.0[4..].as_mut_ptr()),
            len: 12,
            seed: 73,
            stream: 11,
            offset,
            cutoff,
            scale: 2.,
        };
        // SAFETY: three broadcast rows address the same four source cells, or
        // none for drop-all. The disjoint destination is initialized throughout.
        unsafe { f64::BACKWARD.dispatch(BackwardArgs { replay, axes, add: 1 }) };
        for i in 0..12 {
            let logical = offset + i as u64;
            let word = rng::block(73, 11, logical / 4)[(logical % 4) as usize];
            let expected = if word as u64 >= cutoff {
                source[2 * (i % 4)] * 2.
            } else {
                0.
            };
            assert_eq!(output.0[i + 4].to_bits(), expected.to_bits());
        }
        assert_eq!(output.0[3], 37.);
        assert_eq!(output.0[16], 37.);
    }
}

#[test]
fn empty_and_overflowing_ranges_do_not_access_pointers() {
    for (offset, len) in [(u64::MAX, 0), (u64::MAX, 2)] {
        unsafe {
            f32::KERNEL.dispatch(DropoutArgs {
                source: Global::new(core::ptr::null()),
                output: Global::new_mut(core::ptr::null_mut()),
                len,
                seed: 73,
                stream: 0,
                offset,
                cutoff: 0,
                scale: 1.,
            });
        }
    }
}

#[test]
fn packet_output_accepts_a_source_with_only_scalar_alignment() {
    macro_rules! check {
        ($ty:ty, $work:ty) => {{
            let guard: $ty = (37 as $work).conv();
            let mut source = Aligned([guard; 1040]);
            let mut output = Aligned([guard; 1040]);
            for i in 0..256 {
                source.0[i + 1] = ((i % 31) as $work / 8. - 2.).conv();
            }
            assert_eq!(output.0.as_ptr() as usize % 16, 0);
            assert_ne!(unsafe { source.0.as_ptr().add(1) } as usize % 16, 0);
            unsafe {
                <$ty>::KERNEL.dispatch(DropoutArgs {
                    source: Global::new(source.0.as_ptr().add(1)),
                    output: Global::new_mut(output.0.as_mut_ptr()),
                    len: 256,
                    seed: 73,
                    stream: 0x10000000b,
                    offset: 0,
                    cutoff: 1 << 31,
                    scale: 1.75 as $work,
                });
            }
            for i in 0..256 {
                let word = rng::block(73, 0x10000000b, (i / 4) as u64)[i % 4];
                let expected: $ty = if word >= 1 << 31 {
                    (source.0[i + 1].conv::<$work>() * 1.75).conv()
                } else {
                    (0 as $work).conv()
                };
                assert_eq!(output.0[i].to_bits(), expected.to_bits());
            }
            assert!(output.0[256..].iter().all(|value| value.to_bits() == guard.to_bits()));
        }};
    }
    check!(f32, f32);
    check!(f64, f64);
    check!(F16, f32);
    check!(BF16, f32);
}
