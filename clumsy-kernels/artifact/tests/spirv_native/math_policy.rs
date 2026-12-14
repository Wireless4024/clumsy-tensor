//! Device-policy witnesses for activation precision and underflow.
use super::{
    arithmetic_records,
    at,
    at_mut,
    native_activation_reference,
    numeric_conversion_records,
    padded,
    passthrough,
    receipt,
    requirements,
};
use clumsy_compute::{
    BF16,
    F16,
    ops::{
        Affine,
        Silu,
        SiluVariant,
    },
};
use clumsy_kernels_unary::UnaryArgs;

#[test]
#[ignore = "requires qualified Vulkan float controls and prebuilt activation entries"]
fn narrow_silu_rounds_the_native_formula_without_a_floor() {
    let (info, gpu) = passthrough();
    macro_rules! check {
        ($ty:ty, $entry:literal, $codes:expr, $round:expr) => {{
            let codes = $codes;
            let shaders = arithmetic_records(&gpu, &info, $entry);
            let cases: Vec<_> = codes
                .iter()
                .map(|&code| (<$ty>::from_bits(code).to_f32(), 0.0))
                .collect();
            let reference = native_activation_reference(&gpu, &shaders[0], &cases, true);
            let mut input = vec![0x63; 8];
            input.extend(codes.iter().flat_map(|code| code.to_le_bytes()));
            input.extend([0x63; 8]);
            let input = padded(input, 0x63);
            let initial = padded(vec![0x5a; 12 + codes.len() * size_of::<$ty>() + 8], 0x5a);
            let mut expected = initial.clone();
            for (index, &value) in reference.iter().enumerate() {
                let bytes = ($round)(value).to_le_bytes();
                let offset = 12 + index * size_of::<$ty>();
                expected[offset..offset + bytes.len()].copy_from_slice(&bytes);
            }
            let packet = UnaryArgs::<$ty, _>::new(at(8), at_mut(12), codes.len(), Silu::new(SiluVariant::Accurate));
            for shader in shaders {
                for groups in [1, 2] {
                    let actual = gpu.dispatch_packet(&shader, &packet, &[&input, &initial], 1, groups);
                    assert_eq!(actual, expected, "{} groups={groups}", shader.name);
                }
            }
        }};
    }
    check!(
        F16,
        "clumsy_silu_f16_contiguous",
        [0u16, 0x8000, 1, 2, 0x8001, 0x0400, 0x3c00, 0xbc00, 0x4000, 0xc000],
        |value| F16::from_f32(value).to_bits()
    );
    check!(
        BF16,
        "clumsy_silu_bf16_contiguous",
        [0u16, 0x8000, 1, 2, 0x8001, 0x0080, 0x3f80, 0xbf80, 0x4000, 0xc000],
        |value: f32| ((value.to_bits().wrapping_add(0x7fff + ((value.to_bits() >> 16) & 1))) >> 16) as u16
    );
}

#[test]
#[ignore = "requires qualified Vulkan F64/SZN64/RTE64 and prebuilt F64 activation entries"]
fn silu_f64_keeps_own_precision_and_device_underflow() {
    let (_, gpu) = passthrough();
    let entry = "clumsy_silu_f64_contiguous";
    for [caps, modes] in requirements(&receipt(entry)) {
        assert!(caps.as_array().unwrap().contains(&serde_json::json!(10)));
        assert!(!caps.as_array().unwrap().contains(&serde_json::json!(11)));
        assert!(!modes.as_array().unwrap().contains(&serde_json::json!([4459, 64])));
    }
    let values = [
        -8.0f64,
        -2.0,
        -1.0,
        -0.0,
        0.0,
        1.0,
        2.0,
        8.0,
        16_777_217.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::MIN_POSITIVE,
        -750.0,
    ];
    let mut input = vec![0x63; 8];
    input.extend(values.iter().flat_map(|value| value.to_le_bytes()));
    input.extend([0x63; 8]);
    let initial = vec![0x5a; 16 + values.len() * 8 + 16];
    let packet = UnaryArgs::<f64, _>::new(at(8), at_mut(16), values.len(), Silu::new(SiluVariant::Accurate));
    // This same-device control observes an ordinary half-value underflow.
    // It requires no F64 denormal-preservation mode or CPU subnormal oracle.
    let half = numeric_conversion_records(&gpu, "clumsy_affine_f64_contiguous");
    let half_packet = UnaryArgs::<f64, _>::new(at(8), at_mut(16), values.len(), Affine { mul: 0.5, add: 0.0 });
    let control = gpu.dispatch_packet(&half[0], &half_packet, &[&input, &initial], 1, 2);
    for shader in numeric_conversion_records(&gpu, entry) {
        let actual = gpu.dispatch_packet(&shader, &packet, &[&input, &initial], 1, 2);
        let end = 16 + values.len() * 8;
        assert_eq!(&actual[..16], &initial[..16]);
        assert_eq!(&actual[end..], &initial[end..]);
        for (index, &x) in values.iter().enumerate() {
            let begin = 16 + index * 8;
            let value = f64::from_le_bytes(actual[begin..begin + 8].try_into().unwrap());
            if x.is_nan() {
                assert!(value.is_nan());
            } else if x == f64::NEG_INFINITY {
                assert_eq!(value.to_bits(), (-0.0f64).to_bits());
            } else if x == f64::INFINITY || x == 0.0 || x == 16_777_217.0 {
                assert_eq!(value.to_bits(), x.to_bits());
            } else if x.abs() >= f64::MIN_POSITIVE && x > -700.0 {
                let e = (-x.abs()).exp();
                let expected = if x >= 0.0 { x / (1.0 + e) } else { x * e / (1.0 + e) };
                assert!(
                    (value - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                    "x={x}: {value} vs {expected}"
                );
            } else {
                assert!(value.is_finite());
                eprintln!(
                    "SPIRV_F64_UNDERFLOW input={:016x} output={:016x}",
                    x.to_bits(),
                    value.to_bits()
                );
            }
            if x.to_bits() == 1 {
                assert_eq!(
                    &actual[begin..begin + 8],
                    &control[begin..begin + 8],
                    "no synthetic positive floor"
                );
            }
        }
    }
}
