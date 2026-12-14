//! Native output budgets are independent of the retained accurate evaluator.
use clumsy_compute::{
    BF16,
    F8E4M3FN,
    F8E5M2,
    F16,
    Simd128,
    Simd256,
    Simd512,
    math,
    ops::*,
};

#[test]
fn activation_tags_and_configs_have_compact_explicit_layout() {
    use core::mem::{
        align_of,
        offset_of,
        size_of,
    };
    macro_rules! layout {($size:expr;$($ty:ty),+)=>{$({
        assert_eq!(size_of::<$ty>(),$size,stringify!($ty));
        assert_eq!(align_of::<$ty>(),1,stringify!($ty));
    })+};}
    layout!(1;GeluVariant,SigmoidVariant,SiluVariant,TanhVariant,Gelu,Sigmoid,Silu,Tanh);
    assert_eq!(offset_of!(Gelu, variant), 0);
    assert_eq!(offset_of!(Sigmoid, variant), 0);
    assert_eq!(offset_of!(Silu, variant), 0);
    assert_eq!(offset_of!(Tanh, variant), 0);
    assert_eq!(size_of::<[Gelu; 64]>(), 64);
    assert_eq!(
        [
            GeluVariant::Full as u8,
            GeluVariant::Tanh as u8,
            GeluVariant::Quick as u8
        ],
        [0, 1, 2]
    );
    assert_eq!([SigmoidVariant::Native as u8, SigmoidVariant::Accurate as u8], [0, 1]);
    assert_eq!([SiluVariant::Native as u8, SiluVariant::Accurate as u8], [0, 1]);
    assert_eq!([TanhVariant::Native as u8, TanhVariant::Accurate as u8], [0, 1]);
}

fn target_gelu(x: f64, variant: GeluVariant) -> f64 {
    if x == f64::NEG_INFINITY {
        return -0.0;
    }
    match variant {
        GeluVariant::Full => (x * 0.5) * libm::erfc(-x * core::f64::consts::FRAC_1_SQRT_2),
        GeluVariant::Quick => {
            let t = libm::exp(-(1.702 * x).abs());
            (if x >= 0. { x } else { x * t }) / (1.0 + t)
        }
        GeluVariant::Tanh => {
            let z = 2.0 * libm::sqrt(2.0 / core::f64::consts::PI) * (x + 0.044715 * x * x * x);
            let t = libm::exp(-z.abs());
            (if x >= 0. { x } else { x * t }) / (1.0 + t)
        }
    }
}

fn target_tanh_gelu_f32(x: f32) -> f64 {
    let cube = (x * x) * x;
    #[expect(
        clippy::excessive_precision,
        reason = "retain the reference formula's coefficient before f32 rounding"
    )]
    let inner = 0.7978845608028654f32 * (0.044715f32.mul_add(cube, x));
    f64::from((0.5 * x) * (1.0 + libm::tanhf(inner)))
}

#[test]
fn defaults_are_explicit_and_do_not_require_an_input_promise() {
    assert_eq!(Gelu::default(), Gelu::new(GeluVariant::default()));
    assert_eq!(Silu::default(), Silu::new(SiluVariant::default()));
    assert_eq!(Sigmoid::default(), Sigmoid::new(SigmoidVariant::default()));
    assert_eq!(Tanh::default(), Tanh::new(TanhVariant::default()));
    let configured = Gelu::from(GeluVariant::Quick);
    assert_eq!(configured.variant, GeluVariant::Quick);
    assert_eq!(Gelu::VERSION, 4);
    assert_eq!(Sigmoid::VERSION, 3);
    assert_eq!(Silu::VERSION, 3);
    assert_eq!(Tanh::VERSION, 2);
}

#[test]
fn native_formulas_and_accurate_evaluation_are_separate_choices() {
    for v in [GeluVariant::Full, GeluVariant::Tanh, GeluVariant::Quick] {
        let op = Gelu::new(v);
        for i in -16384..=16384 {
            let x = i as f32 / 1024.;
            let reference = target_gelu(f64::from(x), v);
            assert!((f64::from(op.scalar(x)) - reference).abs() <= f64::from(x.abs().max(1.)) / 1024.);
        }
        for x in [f32::MIN, f32::MAX, -0., 0., f32::NEG_INFINITY, f32::INFINITY, f32::NAN] {
            let y = op.scalar(x);
            if x.is_nan() {
                assert!(y.is_nan());
            } else if x == f32::INFINITY {
                assert_eq!(y, x);
            } else {
                assert!(y.is_finite());
                assert_eq!(y.is_sign_negative(), x.is_sign_negative());
            }
        }
        // F64 values must not accidentally pass through a F32 helper.
        assert_eq!(op.scalar(1e100f64), 1e100);
        assert!(op.scalar(-1e100f64).is_finite());
    }
    let x = 1.0f32;
    assert_ne!(
        Gelu::new(GeluVariant::Full).scalar(x).to_bits(),
        Gelu::new(GeluVariant::Tanh).scalar(x).to_bits()
    );
    assert_ne!(
        Gelu::new(GeluVariant::Quick).scalar(x).to_bits(),
        Gelu::new(GeluVariant::Tanh).scalar(x).to_bits()
    );
    assert_eq!(Silu::new(SiluVariant::Accurate).scalar(x), math::silu_f32_accurate(x));
    // PyTorch 2.13 CPU and CUDA agree on this BF16 negative-tail result.
    assert_eq!(
        Gelu::new(GeluVariant::Tanh).scalar(BF16::from_bits(0xc092)).to_bits(),
        0xb66d
    );
}

#[test]
#[ignore = "generate target/compute-variants/math-oracles with tests/activation_reference.py first"]
fn accurate_formulas_improve_on_native_against_mpfr() {
    fn ordered(x: f32) -> u32 {
        let bits = x.to_bits();
        if bits >> 31 != 0 { !bits } else { bits | 0x80000000 }
    }
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/compute-variants/math-oracles");
    let operations: [(&str, fn(f32) -> f32, fn(f32) -> f32, u32); 2] = [
        ("sigmoid", math::sigmoid_f32_accurate, math::sigmoid_f32_approx, 2),
        ("silu", math::silu_f32_accurate, math::silu_f32_approx, 3),
    ];
    for (name, accurate, native, budget) in operations {
        let data = std::fs::read(directory.join(format!("{name}-f32.bin"))).unwrap();
        assert!(data.len() >= 8 && &data[..8] == b"ACTV\x20\0\0\0" && (data.len() - 8) % 17 == 0);
        let (mut maximum, mut native_maximum, mut improved, mut worse) = (0, 0, 0, 0);
        for record in data[8..].as_chunks::<17>().0 {
            let x = f32::from_bits(u32::from_le_bytes(record[..4].try_into().unwrap()));
            let expected = f32::from_bits(u32::from_le_bytes(record[8..12].try_into().unwrap()));
            let actual = accurate(x);
            match record[16] {
                0 => assert!(actual.is_nan(), "{name} input={x:?}"),
                1 => assert_eq!(actual.to_bits(), expected.to_bits(), "{name} input={x:?}"),
                2 => {
                    let error = ordered(actual).abs_diff(ordered(expected));
                    assert!(
                        actual.is_finite()
                            && actual != 0.
                            && actual.is_sign_negative() == expected.is_sign_negative()
                            && error <= budget,
                        "{name} input={x:?}: {actual:?} vs {expected:?}, {error} ULP"
                    );
                    maximum = maximum.max(error);
                    let native_error = ordered(native(x)).abs_diff(ordered(expected));
                    native_maximum = native_maximum.max(native_error);
                    improved += usize::from(error < native_error);
                    worse += usize::from(error > native_error);
                }
                class => panic!("invalid oracle class {class}"),
            }
        }
        assert!(
            improved > 0,
            "{name}: the accuracy variant must improve on Native in the independent corpus"
        );
        assert_eq!(worse, 0, "{name}: no loss against Native on this fixed F32 corpus");
        println!(
            "FORMULA_MPFR {name} rows={} max_ulp={maximum} native_max_ulp={native_maximum} improved={improved} worse={worse}",
            (data.len() - 8) / 17
        );
    }
}

#[test]
fn formula_f64_weighted_tails_retain_representable_results() {
    // Direct defining-formula references from MPFR 4.2.1 at 2048 and 4096 bits,
    // rounded with mpfr_get_d. The larger precision retains 1+tanh in the tail.
    // These selected edge checks do not assert a global F64 ULP bound.
    for (x, expected) in [
        (-1.0, 0xbfd136561454ba86u64),
        (-746.0, 0x800000000000009d),
        (-750.0, 0x8000000000000003),
    ] {
        let actual = math::silu_f64_accurate(x).to_bits();
        let native = math::silu_f64_native(x).to_bits();
        let error = actual.abs_diff(expected);
        let native_error = native.abs_diff(expected);
        assert!(error <= 2, "SiLU({x}): {error} ULP");
        if x < -700. {
            assert!(error < native_error);
        }
        println!("F64_FORMULA SiLU({x}) ulp={error} native_ulp={native_error}");
    }
}

#[test]
fn all_narrow_inputs_satisfy_the_native_stored_output_budget() {
    // Tanh GELU follows ATen's F32 evaluation, including tail cancellation.
    // Other variants use independent F64 formulas. GPU oracles are separate.
    macro_rules! dtype {
        ($ty:ty) => {{
            for bits in 0..=u16::MAX {
                let input = <$ty>::from_bits(bits);
                let x = f64::from(input.to_f32());
                if !x.is_finite() {
                    continue;
                }
                for variant in [GeluVariant::Full, GeluVariant::Tanh, GeluVariant::Quick] {
                    let actual = Gelu::new(variant).scalar(input);
                    let reference = if variant == GeluVariant::Tanh {
                        target_tanh_gelu_f32(x as f32)
                    } else {
                        target_gelu(x, variant)
                    };
                    let expected = <$ty>::from_f64(reference);
                    let distance = actual.to_bits().abs_diff(expected.to_bits());
                    assert!(actual.to_f32().is_finite(), "{} {bits:x} {variant:?}", stringify!($ty));
                    if reference.abs() < 2f64.powi(-20) {
                        assert!((f64::from(actual.to_f32()) - reference).abs() <= 2f64.powi(-20));
                    } else {
                        assert!(
                            distance <= 2,
                            "{} {bits:x} {variant:?}: {} vs {} ({distance} steps)",
                            stringify!($ty),
                            actual.to_f32(),
                            expected.to_f32()
                        );
                    }
                }
                let t = libm::exp(-x.abs());
                let sigmoid = (if x >= 0. { 1.0 } else { t }) / (1.0 + t);
                for (actual, reference) in [
                    (Sigmoid::new(SigmoidVariant::Native).scalar(input), sigmoid),
                    (Silu::new(SiluVariant::Native).scalar(input), x * sigmoid),
                    (Tanh::new(TanhVariant::Native).scalar(input), libm::tanh(x)),
                ] {
                    let expected = <$ty>::from_f64(reference);
                    if reference.abs() < 2f64.powi(-20) {
                        assert!((f64::from(actual.to_f32()) - reference).abs() <= 2f64.powi(-20));
                    } else {
                        assert!(
                            actual.to_bits().abs_diff(expected.to_bits()) <= 2,
                            "{} {bits:x}",
                            stringify!($ty)
                        );
                    }
                }
            }
        }};
    }
    dtype!(BF16);
    dtype!(F16);
}

#[test]
fn every_variant_preserves_packet_order_and_scalar_semantics() {
    fn check_f32(op: &impl UnaryOp<f32, Output = f32>) {
        for input in [
            [-0.0, 0.0, 1.0, -2.0],
            [-8.0, -1.0e-30, 3.0, 8.0],
            [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -3.3],
        ] {
            let input = std::hint::black_box(input);
            let actual = op.vector128(Simd128::from_buffer(input));
            for (actual, input) in actual.into_iter().zip(input) {
                let expected = op.scalar(input);
                if expected.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(actual.to_bits(), expected.to_bits(), "input={input:?}");
                }
            }
        }
    }
    macro_rules! check {
        ($op:expr,$ty:ty,$values:expr) => {{
            let op = $op;
            let values: $ty = $values;
            let _ = values;
            macro_rules! packet {
                ($packet:ident,$method:ident) => {{
                    let input = $packet::<$ty>::from_buffer(core::array::from_fn(|i| {
                        <$ty>::from_f32([-4f32, -0., 0., 0.5, 1., 2., 3., 4.][i % 8])
                    }));
                    let got = op.$method(input);
                    for (&x, &y) in input.into_buffer().iter().zip(got.iter()) {
                        assert_eq!(y.to_bits(), op.scalar(x).to_bits());
                    }
                }};
            }
            packet!(Simd128, vector128);
            packet!(Simd256, vector256);
            packet!(Simd512, vector512);
        }};
    }
    for variant in [GeluVariant::Full, GeluVariant::Tanh, GeluVariant::Quick] {
        let op = Gelu::new(variant);
        check_f32(&op);
        check!(op, BF16, BF16::ZERO);
        check!(op, F16, F16::ZERO);
        check!(op, F8E4M3FN, F8E4M3FN::from_bits(0));
        check!(op, F8E5M2, F8E5M2::from_bits(0));
    }
    for variant in [TanhVariant::Native, TanhVariant::Accurate] {
        check_f32(&Tanh::new(variant));
    }
}

#[cfg(feature = "serde")]
#[test]
fn configuration_round_trips_variants_and_rejects_removed_input_configs() {
    for variant in [GeluVariant::Full, GeluVariant::Tanh, GeluVariant::Quick] {
        let op = Gelu::new(variant);
        let json = serde_json::to_string(&op.config()).unwrap();
        let restored = Gelu::from_config(serde_json::from_str(&json).unwrap()).unwrap();
        assert_eq!(op, restored);
        assert!(json.contains("variant") && !json.contains("input"));
    }
    for json in [
        "{}",
        r#"{"variant":"l2"}"#,
        r#"{"variant":"tanh_accurate"}"#,
        r#"{"variant":"tanh","input":"general"}"#,
        r#"{"variant":"tanh","input":"bounded_abs8"}"#,
        r#"{"variant":"tanh","input":"bounded_abs87"}"#,
        r#"{"variant":"tanh","input":"general","typo":true}"#,
    ] {
        assert!(serde_json::from_str::<Gelu>(json).is_err(), "{json}");
    }
    assert!(serde_json::from_str::<Silu>(r#"{"variant":"native","input":"bounded_abs87"}"#).is_err());
    assert!(serde_json::from_str::<Sigmoid>(r#"{"variant":"native","input":"bounded_abs87"}"#).is_err());
    let op: Silu = serde_json::from_str(r#"{"variant":"native"}"#).unwrap();
    assert_eq!(op, Silu::new(SiluVariant::Native));
}
