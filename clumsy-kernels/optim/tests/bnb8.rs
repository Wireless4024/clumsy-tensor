use clumsy_compute::{
    Cast,
    memory::Global,
};
use clumsy_kernels_optim::{
    AdamWConfig,
    bnb8::*,
};

#[test]
fn codebooks_and_all_midpoint_neighbors_match_the_format() {
    let fixture = include_bytes!("fixtures/bnb8-codebooks.bin");
    for (index, value) in SIGNED.iter().chain(UNSIGNED.iter()).enumerate() {
        assert_eq!(
            value.to_bits(),
            u32::from_le_bytes(fixture[4 * index..4 * index + 4].try_into().unwrap())
        );
    }
    for (table, signed) in [(&SIGNED, true), (&UNSIGNED, false)] {
        let encode = |x| {
            if signed {
                encode_signed(x, 1.)
            } else {
                encode_unsigned(x, 1.)
            }
        };
        for (index, &value) in table.iter().enumerate() {
            assert_eq!(encode(value), index as u8);
        }
        for index in 0..255 {
            let middle = (table[index] + table[index + 1]) * 0.5;
            for (x, mut code) in [
                (middle.next_down(), index),
                (middle, if index % 2 == 0 { index } else { index + 1 }),
                (middle.next_up(), index + 1),
            ] {
                if signed && code == 127 && x.is_sign_negative() {
                    code = 126;
                } else if !signed && index == 0 {
                    code = 1;
                }
                assert_eq!(encode(x), code as u8, "signed={signed} i={index} x={x:e}");
            }
        }
    }
    assert_eq!(encode_signed(-0., 0.), 126);
    assert_eq!(encode_signed(0., 0.), 127);
    assert_eq!(encode_unsigned(9., 0.), 0);
    assert_eq!(encode_unsigned(-0., 1.), 0);
    assert_eq!(encode_unsigned(f32::MIN_POSITIVE, f32::MAX), 1);
    assert_eq!(encode_signed(-2., 1.), 0);
    assert_eq!(encode_signed(2., 1.), 255);
}
#[test]
fn phased_native_algorithm_updates_from_fresh_moments_and_encodes_new_scales() {
    for len in [0usize, 1, 255, 256, 257, 1025] {
        for nesterov in [false, true] {
            let mut parameter = vec![2f32; len];
            let mut gradient: Vec<f32> = (0..len).map(|i| (i % 31) as f32 - 15.).collect();
            let mut first = vec![127u8; len];
            let mut second = vec![0u8; len];
            let blocks = len.div_ceil(BLOCK);
            let mut sm = vec![0f32; blocks];
            let mut sv = vec![0f32; blocks];
            let mut status = vec![99u8; blocks];
            for step in 1..=3 {
                if len >= 255 {
                    // Keep one small variance beside large gradients, then stop
                    // supplying it. An adjacent truly inactive lane stays zero.
                    gradient[0] = if step == 1 { 1e-3 } else { 0. };
                    gradient[1] = 0.;
                }
                let config = AdamWConfig {
                    nesterov,
                    learning_rate: 0.1,
                    beta1: 0.5,
                    beta2: 0.25,
                    epsilon: 1.,
                    weight_decay: 0.2,
                };
                let old = parameter.clone();
                let decoded_m: Vec<_> = (0..len).map(|i| decode_signed(first[i], sm[i / BLOCK])).collect();
                let decoded_v: Vec<_> = (0..len).map(|i| decode_unsigned(second[i], sv[i / BLOCK])).collect();
                let coefficients = config.prepare(step).unwrap();
                let mut args = Bnb8Args {
                    parameter: Global::new_mut(parameter.as_mut_ptr()),
                    master: Global::new_mut(core::ptr::null_mut()),
                    gradient: Global::new(gradient.as_ptr().cast()),
                    first: Global::new_mut(first.as_mut_ptr()),
                    second: Global::new_mut(second.as_mut_ptr()),
                    first_scale: Global::new_mut(sm.as_mut_ptr()),
                    second_scale: Global::new_mut(sv.as_mut_ptr()),
                    status: Global::new_mut(status.as_mut_ptr()),
                    len: len as u64,
                    use_master: 0,
                    gradient_bf16: 0,
                    coefficients,
                };
                let admit = args.kernel().admission().unwrap();
                assert_eq!(admit(&args), Ok(len as u64));
                if len > 0 {
                    args.gradient_bf16 = 2;
                    assert!(admit(&args).is_err());
                    args.gradient_bf16 = 0;
                }
                unsafe {
                    args.dispatch();
                }
                assert!(status.iter().all(|&v| v == 0));
                if len >= 255 && step == 1 {
                    assert_eq!(&second[..2], &[1, 0]);
                }
                let mut next_m = vec![0f32; len];
                let mut next_v = vec![0f32; len];
                for i in 0..len {
                    next_m[i] = (-0.5f32).mul_add(gradient[i] - decoded_m[i], gradient[i]);
                    next_v[i] = 0.25 * decoded_v[i] + (0.75 * gradient[i]) * gradient[i];
                    let direction = if nesterov {
                        coefficients.momentum_scale * next_m[i] + 0.5 * gradient[i]
                    } else {
                        next_m[i]
                    };
                    let expected = old[i] * coefficients.decay
                        + (-coefficients.step_size * direction)
                            / (next_v[i].sqrt() / ((1. - 0.25f64.powi(step as i32)).sqrt() as f32) + 1.);
                    assert!((parameter[i] - expected).abs() < 2e-6, "len={len} i={i}");
                }
                for block in 0..blocks {
                    let range = block * BLOCK..((block + 1) * BLOCK).min(len);
                    let expected_m = next_m[range.clone()].iter().fold(0f32, |m, x| m.max(x.abs()));
                    let expected_v = next_v[range.clone()].iter().fold(0f32, |m, x| m.max(x.abs()));
                    assert_eq!(sm[block], expected_m);
                    assert_eq!(sv[block], expected_v);
                    for i in range {
                        assert_eq!(first[i], encode_signed(next_m[i], sm[block]));
                        assert_eq!(second[i], encode_unsigned(next_v[i], sv[block]));
                    }
                }
            }
        }
    }
}
#[test]
fn bf16_shadow_and_master_are_independent_and_nonfinite_state_is_reported() {
    let mut parameter = [2f32.conv::<clumsy_compute::BF16>()];
    let gradient = [1f32.conv::<clumsy_compute::BF16>()];
    let mut master = [2f32];
    let mut first = [127u8];
    let mut second = [0u8];
    let mut sm = [0f32];
    let mut sv = [0f32];
    let mut status = [99u8];
    let config = AdamWConfig {
        learning_rate: 0.0001,
        beta1: 0.,
        beta2: 0.,
        epsilon: 1.,
        weight_decay: 0.,
        nesterov: true,
    };
    for step in 1..=3 {
        unsafe {
            Bnb8Args {
                parameter: Global::new_mut(parameter.as_mut_ptr()),
                master: Global::new_mut(master.as_mut_ptr()),
                gradient: Global::new(gradient.as_ptr().cast()),
                first: Global::new_mut(first.as_mut_ptr()),
                second: Global::new_mut(second.as_mut_ptr()),
                first_scale: Global::new_mut(sm.as_mut_ptr()),
                second_scale: Global::new_mut(sv.as_mut_ptr()),
                status: Global::new_mut(status.as_mut_ptr()),
                len: 1,
                use_master: 1,
                gradient_bf16: 1,
                coefficients: config.prepare(step).unwrap(),
            }
            .dispatch();
        }
    }
    assert_eq!(parameter[0].conv::<f32>(), 2.);
    assert!(master[0] < 1.9999);
    assert_eq!(status, [0]);
    for value in [
        0.,
        -0.,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        f32::MAX,
        -f32::from_bits(1),
        -1.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ] {
        sm[0] = value;
        unsafe {
            Bnb8Args {
                parameter: Global::new_mut(parameter.as_mut_ptr()),
                master: Global::new_mut(master.as_mut_ptr()),
                gradient: Global::new(gradient.as_ptr().cast()),
                first: Global::new_mut(first.as_mut_ptr()),
                second: Global::new_mut(second.as_mut_ptr()),
                first_scale: Global::new_mut(sm.as_mut_ptr()),
                second_scale: Global::new_mut(sv.as_mut_ptr()),
                status: Global::new_mut(status.as_mut_ptr()),
                len: 1,
                use_master: 1,
                gradient_bf16: 1,
                coefficients: config.prepare(4).unwrap(),
            }
            .dispatch();
        }
        assert_eq!(
            status,
            [u8::from(!(value.is_finite() && value >= 0.))],
            "scale bits {:08x}",
            value.to_bits()
        );
    }
}
