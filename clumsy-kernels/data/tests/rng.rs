use clumsy_compute::{
    BF16,
    memory::Global,
};
use clumsy_kernels_data::arguments::{
    NormalArgs,
    UniformArgs,
};

#[test]
fn shader_random_packets_keep_full_width_state_and_bounded_views() {
    use clumsy_compute::shader_arg::{
        ShaderArg,
        ShaderForm,
    };

    fn check<A: ShaderArg>(packet: &A, form: ShaderForm<A>, state: [(usize, u64); 3], len: usize) {
        let mut bytes = vec![0; size_of::<A>().next_multiple_of(4)];
        packet.encode(bytes.as_mut_slice(), 0);
        assert_eq!(form.views(), 1);
        assert!(form.decodes(&bytes));
        for (at, value) in state {
            assert_eq!(&bytes[at..at + 8], &value.to_le_bytes());
        }
        bytes[len..len + 8].copy_from_slice(&(1u64 << 32).to_le_bytes());
        assert!(!form.decodes(&bytes), "length keeps the bounded shader form");
        bytes[len..len + 8].copy_from_slice(&17u64.to_le_bytes());
        bytes[..8].copy_from_slice(&(1u64 << 31).to_le_bytes());
        assert!(!form.decodes(&bytes), "view offsets keep the donor's signed bound");
        bytes[..8].copy_from_slice(&1u64.to_le_bytes());
        assert!(!form.decodes(&bytes), "a scalar-misaligned output view");
    }

    macro_rules! dtype {
        ($ty:ty) => {
            for (seed, stream, offset) in [
                (1u64 << 32, 3u64 << 32, 4 * u32::MAX as u64 - 3),
                (u64::MAX, u64::MAX, u64::MAX - 16),
            ] {
                let uniform = UniformArgs::<$ty, f32> {
                    output: Global::new_mut(core::ptr::without_provenance_mut(16)),
                    len: 17,
                    seed,
                    stream,
                    offset,
                    min: 0.,
                    max: 1.,
                };
                let normal = NormalArgs::<$ty, f32> {
                    output: uniform.output,
                    len: uniform.len,
                    seed,
                    stream,
                    offset,
                    mean: 0.,
                    std: 1.,
                };
                check(
                    &uniform,
                    uniform.kernel().shader_form().expect("uniform shader packet form"),
                    [
                        (core::mem::offset_of!(UniformArgs<$ty, f32>, seed), seed),
                        (core::mem::offset_of!(UniformArgs<$ty, f32>, stream), stream),
                        (core::mem::offset_of!(UniformArgs<$ty, f32>, offset), offset),
                    ],
                    core::mem::offset_of!(UniformArgs<$ty, f32>, len),
                );
                check(
                    &normal,
                    normal.kernel().shader_form().expect("normal shader packet form"),
                    [
                        (core::mem::offset_of!(NormalArgs<$ty, f32>, seed), seed),
                        (core::mem::offset_of!(NormalArgs<$ty, f32>, stream), stream),
                        (core::mem::offset_of!(NormalArgs<$ty, f32>, offset), offset),
                    ],
                    core::mem::offset_of!(NormalArgs<$ty, f32>, len),
                );
            }
        };
    }
    dtype!(f32);
    dtype!(BF16);
}

#[test]
fn random_admission_counts_intersecting_philox_blocks() {
    macro_rules! check {
        ($ty:ty, $lanes:literal) => {{
            for (offset, len, groups) in [
                (u64::MAX, 0, Some(0)),
                (u64::MAX, 1, Some(1)),
                (u64::MAX, 2, None),
                (1, $lanes, Some(2)),
                (0, $lanes * 65, Some(65)),
            ] {
                let uniform = UniformArgs::<$ty, _> {
                    output: Global::new_mut(core::ptr::null_mut()),
                    len,
                    seed: 0,
                    stream: 0,
                    offset,
                    min: 0.,
                    max: 1.,
                };
                let normal = NormalArgs::<$ty, _> {
                    output: uniform.output,
                    len,
                    seed: 0,
                    stream: 0,
                    offset,
                    mean: 0.,
                    std: 1.,
                };
                assert_eq!(uniform.kernel().admission().unwrap()(&uniform).ok(), groups);
                assert_eq!(normal.kernel().admission().unwrap()(&normal).ok(), groups);
            }
        }};
    }
    check!(f32, 4);
    check!(BF16, 4);
    check!(f64, 2);
}

#[test]
fn f64_unit_and_scaled_uniform_preserve_the_original_bits() {
    use clumsy_compute::rng;
    let guard = f64::from_bits(0x7ff8_0000_0000_0001);
    for len in [0usize, 1, 2, 3, 17, 255, 256, 257] {
        for offset in [
            0,
            1,
            2,
            2 * u32::MAX as u64 - 1,
            u64::MAX - len.saturating_sub(1) as u64,
        ] {
            for (min, max) in [
                (0f64, 1.),
                (-0., 1.),
                (-2., 3.),
                (0., f64::MIN_POSITIVE),
                (1., 1. + f64::EPSILON),
            ] {
                let mut output = vec![guard; len + 2];
                let args = UniformArgs {
                    output: Global::from(&mut output[1..]),
                    len: len as u64,
                    seed: 91,
                    stream: 3,
                    offset,
                    min,
                    max,
                };
                unsafe {
                    args.kernel().dispatch(args);
                }
                for i in 0..len {
                    let at = offset + i as u64;
                    let words = rng::block(91, 3, at / 2);
                    let lane = (at % 2) as usize * 2;
                    let sample = rng::uniform_f64(rng::join(words[lane], words[lane + 1]));
                    let expected = ((max - min) * sample + min).min(max.next_down());
                    assert_eq!(
                        output[i + 1].to_bits(),
                        expected.to_bits(),
                        "offset={offset} len={len} i={i} bounds={min},{max}"
                    );
                }
                assert_eq!(output[0].to_bits(), guard.to_bits());
                assert_eq!(output[len + 1].to_bits(), guard.to_bits());
            }
        }
    }
}

#[test]
fn bf16_host_tiles_preserve_f32_rounding_offsets_partitions_and_canaries() {
    for len in [0usize, 1, 255, 256, 257, 513, 1027] {
        for offset in [
            0,
            1,
            3,
            4 * u32::MAX as u64 - 3,
            u64::MAX - len.saturating_sub(1) as u64,
        ] {
            for normal in [false, true] {
                let mut wide = vec![0f32; len];
                let guard = BF16::from_bits(0x7fc1);
                let mut whole = vec![guard; len + 2];
                let mut split = whole.clone();
                unsafe {
                    if normal {
                        let args = NormalArgs {
                            output: Global::from(&mut wide[..]),
                            len: len as u64,
                            seed: 91,
                            stream: 3,
                            offset,
                            mean: 1.25f32,
                            std: 2.5,
                        };
                        args.kernel().dispatch(args);
                    } else {
                        let args = UniformArgs {
                            output: Global::from(&mut wide[..]),
                            len: len as u64,
                            seed: 91,
                            stream: 3,
                            offset,
                            min: -2f32,
                            max: 3.,
                        };
                        args.kernel().dispatch(args);
                    }
                    let fill = |output, len, offset| {
                        if normal {
                            let args = NormalArgs {
                                output,
                                len,
                                seed: 91,
                                stream: 3,
                                offset,
                                mean: 1.25f32,
                                std: 2.5,
                            };
                            args.kernel().dispatch(args);
                        } else {
                            let args = UniformArgs {
                                output,
                                len,
                                seed: 91,
                                stream: 3,
                                offset,
                                min: -2f32,
                                max: 3.,
                            };
                            args.kernel().dispatch(args);
                        }
                    };
                    fill(Global::from(&mut whole[1..]), len as u64, offset);
                    let first = len.min(129);
                    fill(Global::from(&mut split[1..]), first as u64, offset);
                    if first < len {
                        fill(
                            Global::from(&mut split[1 + first..]),
                            (len - first) as u64,
                            offset + first as u64,
                        );
                    }
                }
                for i in 0..len {
                    let expected = BF16::from_f32(wide[i]).to_bits();
                    assert_eq!(
                        whole[i + 1].to_bits(),
                        expected,
                        "len={len} offset={offset} normal={normal} i={i}"
                    );
                    assert_eq!(split[i + 1].to_bits(), expected);
                }
                for output in [&whole, &split] {
                    assert_eq!(output[0].to_bits(), guard.to_bits());
                    assert_eq!(output[len + 1].to_bits(), guard.to_bits());
                }
            }
        }
    }
}

#[test]
fn all_six_fills_match_scalar_samples_at_packet_boundaries_and_offsets() {
    use clumsy_compute::rng;
    let mut checked = 0usize;
    macro_rules! dtype {
        ($ty:ty,$work:ty,$lanes:expr,$convert:expr,$uniform:expr,$normal:expr) => {{
            for len in [
                0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 255, 256, 257, 511, 513, 1027, 4099,
            ] {
                for offset in [
                    0u64,
                    1,
                    3,
                    4 * u32::MAX as u64 - 3,
                    u64::MAX - len.saturating_sub(1) as u64,
                ] {
                    for normal in [false, true] {
                        for &(a, b) in &[
                            (0. as $work, 1. as $work),
                            (-2. as $work, 3. as $work),
                            (1.25 as $work, 2.5 as $work),
                        ] {
                            let sentinel = ($convert)(-77. as $work);
                            let mut out = vec![sentinel; len + 2];
                            let fill = |output, len, offset| unsafe {
                                if normal {
                                    let args = NormalArgs {
                                        output,
                                        len,
                                        seed: 0x123456789abcdef0,
                                        stream: 0x100000001,
                                        offset,
                                        mean: a,
                                        std: b,
                                    };
                                    args.kernel().dispatch(args);
                                } else {
                                    let args = UniformArgs {
                                        output,
                                        len,
                                        seed: 0x123456789abcdef0,
                                        stream: 0x100000001,
                                        offset,
                                        min: a,
                                        max: b,
                                    };
                                    args.kernel().dispatch(args);
                                }
                            };
                            fill(Global::from(&mut out[1..]), len as u64, offset);
                            for i in 0..len {
                                let logical = offset + i as u64;
                                let words = rng::block(0x123456789abcdef0, 0x100000001, logical / $lanes);
                                let lane = (logical % $lanes) as usize;
                                let sample = if normal {
                                    ($normal)(words, lane)
                                } else {
                                    ($uniform)(words, lane)
                                };
                                let expected = ($convert)(if normal {
                                    a + b * sample
                                } else {
                                    ((b - a) * sample + a).min(b.next_down())
                                });
                                assert_eq!(
                                    out[i + 1].to_bits(),
                                    expected.to_bits(),
                                    "{} normal={normal} len={len} offset={offset} i={i}",
                                    stringify!($ty)
                                );
                            }
                            for index in [0, len + 1] {
                                assert_eq!(out[index].to_bits(), sentinel.to_bits());
                            }
                            if len > 1 {
                                let mut split = vec![sentinel; len + 2];
                                let first = len / 2 + 1;
                                fill(Global::from(&mut split[1..]), first as u64, offset);
                                if first < len {
                                    fill(
                                        Global::from(&mut split[1 + first..]),
                                        (len - first) as u64,
                                        offset + first as u64,
                                    );
                                }
                                for (a, b) in out.iter().zip(&split) {
                                    assert_eq!(a.to_bits(), b.to_bits());
                                }
                            }
                            checked += 1;
                        }
                    }
                }
            }
        }};
    }
    let uniform32 = |w: [u32; 4], lane| rng::uniform_f32(w[lane]);
    let normal32 = |w: [u32; 4], lane: usize| rng::normal_f32(w[2 * (lane / 2)], w[2 * (lane / 2) + 1])[lane % 2];
    dtype!(f32, f32, 4, |x: f32| x, uniform32, normal32);
    dtype!(BF16, f32, 4, BF16::from_f32, uniform32, normal32);
    dtype!(
        f64,
        f64,
        2,
        |x: f64| x,
        |w: [u32; 4], lane: usize| rng::uniform_f64(rng::join(w[2 * lane], w[2 * lane + 1])),
        |w: [u32; 4], lane: usize| rng::normal_f64(rng::join(w[0], w[1]), rng::join(w[2], w[3]))[lane]
    );
    assert_eq!(checked, 1800);
    println!("RNG_BATCH_BOUNDARIES cases={checked} exact_scalar_equivalence=true partitioning=true guards=true");
}
