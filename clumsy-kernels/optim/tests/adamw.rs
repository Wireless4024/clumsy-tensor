use clumsy_compute::memory::Global;
use clumsy_kernels_optim::{
    AdamWConfig,
    arguments::AdamWArgs,
};

fn config() -> AdamWConfig {
    AdamWConfig {
        nesterov: false,
        learning_rate: 0.1,
        beta1: 0.5,
        beta2: 0.25,
        epsilon: 1.,
        weight_decay: 0.2,
    }
}
fn close(actual: f32, expected: f64) {
    assert!((f64::from(actual) - expected).abs() < 2e-7, "{actual} != {expected}");
}

#[test]
fn nesterov_uses_the_same_entry_and_paper_bias_correction() {
    let config = AdamWConfig {
        nesterov: true,
        ..config()
    };
    let mut p = [2f32];
    let mut m = [0f32];
    let mut v = [0f32];
    let mut expected_p = 2f64;
    let mut expected_m = 0f64;
    let mut expected_v = 0f64;
    for (step, gradient) in [3f32, -1., 0., 2.].into_iter().enumerate() {
        let t = step as i32 + 1;
        let g = [gradient];
        let args = AdamWArgs {
            parameter: Global::from(&mut p[..]),
            first: Global::from(&mut m[..]),
            second: Global::from(&mut v[..]),
            gradient: Global::from(&g[..]),
            len: 1,
            coefficients: config.prepare(t as u64).unwrap(),
        };
        assert_eq!(args.kernel().name(), "clumsy_adamw_f32");
        unsafe {
            args.dispatch();
        }
        let g = f64::from(gradient);
        expected_m = 0.5 * expected_m + 0.5 * g;
        expected_v = 0.25 * expected_v + 0.75 * g * g;
        let numerator = 0.5 * expected_m / (1. - 0.5f64.powi(t + 1)) + 0.5 * g / (1. - 0.5f64.powi(t));
        expected_p = 0.98 * expected_p - 0.1 * numerator / ((expected_v / (1. - 0.25f64.powi(t))).sqrt() + 1.);
        close(p[0], expected_p);
        close(m[0], expected_m);
        close(v[0], expected_v);
    }
    let c = config.prepare(u64::MAX).unwrap();
    assert_eq!(c.momentum_scale, config.beta1);
    let zero = AdamWConfig { beta1: 0., ..config }.prepare(1).unwrap();
    assert_eq!(zero.momentum_scale, 0.);
}

#[test]
fn exported_entry_matches_hand_derived_updates_and_preserves_guards() {
    let mut p = [99f32, 2., 99.];
    let mut m = [99f32, 0., 99.];
    let mut v = m;
    let g = [99f32, 3., 99.];
    let args = AdamWArgs {
        parameter: Global::from(&mut p[1..]),
        first: Global::from(&mut m[1..]),
        second: Global::from(&mut v[1..]),
        gradient: Global::from(&g[1..]),
        len: 1,
        coefficients: config().prepare(1).unwrap(),
    };
    assert_eq!(args.kernel().name(), "clumsy_adamw_f32");
    unsafe {
        args.dispatch();
    }
    close(p[1], 377. / 200.);
    assert_eq!(m[1], 1.5);
    assert_eq!(v[1], 6.75);
    let next = [99f32, -1., 99.];
    unsafe {
        AdamWArgs {
            parameter: Global::from(&mut p[1..]),
            first: Global::from(&mut m[1..]),
            second: Global::from(&mut v[1..]),
            gradient: Global::from(&next[1..]),
            len: 1,
            coefficients: config().prepare(2).unwrap(),
        }
        .dispatch();
    }
    close(p[1], 18473. / 10000. - (1. / 30.) / ((13f64 / 5.).sqrt() + 1.));
    assert_eq!(m[1], 0.25);
    assert_eq!(v[1], 39. / 16.);
    for values in [p, m, v] {
        assert_eq!(values[0], 99.);
        assert_eq!(values[2], 99.);
    }
    assert_eq!(g, [99., 3., 99.]);
    assert_eq!(next, [99., -1., 99.]);
}

#[test]
fn empty_work_touches_no_pointer_and_large_counts_do_not_wrap() {
    unsafe {
        AdamWArgs {
            parameter: Global::new_mut(core::ptr::null_mut()),
            first: Global::new_mut(core::ptr::null_mut()),
            second: Global::new_mut(core::ptr::null_mut()),
            gradient: Global::new(core::ptr::null()),
            len: 0,
            coefficients: config().prepare(1).unwrap(),
        }
        .dispatch();
    }
    let config = AdamWConfig {
        beta1: f32::from_bits(1f32.to_bits() - 1),
        beta2: 0.,
        ..config()
    };
    let c = config.prepare(u64::MAX).unwrap();
    assert_eq!(c.step_size, config.learning_rate);
    assert_eq!(c.correction2_recip_sqrt, 1.);
    assert!(config.prepare(0).is_err());
}

#[test]
fn invalid_configuration_is_rejected_before_preparation() {
    for bad in [
        AdamWConfig {
            learning_rate: -1.,
            ..config()
        },
        AdamWConfig {
            learning_rate: f32::INFINITY,
            ..config()
        },
        AdamWConfig { beta1: 1., ..config() },
        AdamWConfig {
            beta2: f32::NAN,
            ..config()
        },
        AdamWConfig {
            epsilon: 0.,
            ..config()
        },
        AdamWConfig {
            weight_decay: -1.,
            ..config()
        },
        AdamWConfig {
            learning_rate: f32::MAX,
            weight_decay: f32::MAX,
            ..config()
        },
    ] {
        assert!(bad.prepare(1).is_err());
    }
}

#[test]
fn both_preparers_reject_a_step_size_beyond_f32() {
    // The learning rate is valid; dividing it by the first bias correction is
    // what leaves F32.
    let config = AdamWConfig {
        learning_rate: 1e38,
        beta1: 0.9,
        weight_decay: 0.,
        ..config()
    };
    config.validate().unwrap();
    assert_eq!(config.prepare(1).unwrap_err(), config.prepare_typed(1).unwrap_err());
    // Once the correction is close to one the same rate fits in both.
    assert!(config.prepare(100).unwrap().step_size.is_finite());
    assert!(config.prepare_typed(100).unwrap().step_size.is_finite());
}

#[cfg(feature = "serde")]
#[test]
fn config_roundtrips_with_explicit_effective_f32_values() {
    let json = serde_json::to_string(&config()).unwrap();
    assert_eq!(serde_json::from_str::<AdamWConfig>(&json).unwrap(), config());
}
