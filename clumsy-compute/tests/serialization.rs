#![cfg(feature = "serde")]
use clumsy_compute::ops::{
    self,
    Operation,
    OperationConfig,
    OperationConfigVisitor,
    ScalarConfig,
    ScalarConfigFamily,
};
use clumsy_compute::{
    BF16,
    DType,
    F4E2M1FN,
    F8E4M3FN,
    F8E5M2,
    F8E8M0FNU,
    F16,
    Literal,
    LiteralValue,
    LiteralVisitor,
};
use core::num::NonZeroU32;

#[test]
fn dtype_names_preserve_the_model_wire_contract() {
    let expected = [
        "u8",
        "i8",
        "u16",
        "i16",
        "u24",
        "u32",
        "i32",
        "u64",
        "i64",
        "f32",
        "f64",
        "c64",
        "c128",
        "f16",
        "bf16",
        "f8_e4m3fn",
        "f8_e5m2",
        "f8_e8m0fnu",
        "f4_e2m1fn_padded",
    ];
    for (dtype, name) in DType::ALL.into_iter().zip(expected) {
        let text = serde_json::to_string(&dtype).unwrap();
        assert_eq!(text, format!("\"{name}\""));
        assert_eq!(serde_json::from_str::<DType>(&text).unwrap(), dtype);
        assert_eq!(
            serde_json::from_value::<DType>(serde_json::Value::String(name.to_owned())).unwrap(),
            dtype
        );
    }
    assert_eq!(serde_json::from_str::<DType>(r#""\u0075\u0038""#).unwrap(), DType::U8);
}
#[test]
fn composite_dtype_objects_preserve_parameters_and_respect_allocation_mode() {
    let expansions = [1, 2, 3, 4, 5, 8, 16, 17, 256, u32::MAX].into_iter().flat_map(|limbs| {
        [
            (
                DType::FloatExpansion32 {
                    limbs: NonZeroU32::new(limbs).unwrap(),
                },
                "float_expansion32",
                limbs,
            ),
            (
                DType::FloatExpansion64 {
                    limbs: NonZeroU32::new(limbs).unwrap(),
                },
                "float_expansion64",
                limbs,
            ),
        ]
    });
    let integers = [1, 3, 8, u32::MAX].into_iter().flat_map(|limbs| {
        [
            (
                DType::BigInteger {
                    limbs: NonZeroU32::new(limbs).unwrap(),
                },
                "big_integer",
                limbs,
            ),
            (
                DType::UBigInteger {
                    limbs: NonZeroU32::new(limbs).unwrap(),
                },
                "u_big_integer",
                limbs,
            ),
        ]
    });
    let decimals = [1, 3, 8, 15, u32::MAX].into_iter().flat_map(|limbs| {
        let count = NonZeroU32::new(limbs).unwrap();
        [
            (DType::BigDecimal { limbs: count }, "big_decimal", limbs),
            (DType::ComplexDecimal { limbs: count }, "complex_decimal", limbs),
        ]
    });
    for (dtype, kind, limbs) in expansions.chain(integers).chain(decimals) {
        let text = format!(r#"{{"kind":"{kind}","meta":{{"limbs":{limbs}}}}}"#);
        assert_eq!(serde_json::to_string(&dtype).unwrap(), text);
        assert_eq!(serde_json::from_str::<DType>(&text).unwrap(), dtype);
        assert_eq!(
            serde_json::from_value::<DType>(serde_json::to_value(dtype).unwrap()).unwrap(),
            dtype
        );
        let reversed = format!(r#"{{"meta":{{"limbs":{limbs}}},"kind":"{kind}"}}"#);
        let decoded = serde_json::from_str::<DType>(&reversed);
        if cfg!(feature = "alloc") {
            assert_eq!(decoded.unwrap(), dtype);
        } else {
            assert!(decoded.unwrap_err().to_string().contains("must precede \"meta\""));
        }
    }
}
#[test]
fn composite_dtype_rejects_zero_limb_metadata() {
    for kind in [
        "float_expansion32",
        "float_expansion64",
        "big_integer",
        "u_big_integer",
        "big_decimal",
        "complex_decimal",
    ] {
        let text = format!(r#"{{"kind":"{kind}","meta":{{"limbs":0}}}}"#);
        assert!(serde_json::from_str::<DType>(&text).is_err(), "{text}");
        let value = serde_json::json!({"kind":kind,"meta":{"limbs":0}});
        assert!(serde_json::from_value::<DType>(value).is_err(), "{kind}");
        if cfg!(feature = "alloc") {
            let reversed = format!(r#"{{"meta":{{"limbs":0}},"kind":"{kind}"}}"#);
            assert!(serde_json::from_str::<DType>(&reversed).is_err(), "{reversed}");
        }
    }
}

#[test]
fn dtype_visitor_rejects_malformed_descriptors() {
    for text in [
        r#""not_a_dtype""#,
        r#""U8""#,
        r#""f8e4m3fn""#,
        r#""float_expansion64""#,
        "null",
        "true",
        "8",
        "8.5",
        r#"["u8"]"#,
        "{}",
        r#"{"u8":null}"#,
        r#"{"kind":"u8"}"#,
        r#"{"kind":"unknown","meta":{"limbs":4}}"#,
        r#"{"Kind":"float_expansion64","meta":{"limbs":4}}"#,
        r#"{"kind":"float_expansion64"}"#,
        r#"{"meta":{"limbs":4}}"#,
        r#"{"kind":"float_expansion64","meta":{}}"#,
        r#"{"kind":"float_expansion64","meta":{"limbs":-1}}"#,
        r#"{"kind":"float_expansion64","meta":{"limbs":"4"}}"#,
        r#"{"kind":"float_expansion64","meta":{"limbs":4294967296}}"#,
        r#"{"kind":"float_expansion64","meta":{"limbs":4,"extra":0}}"#,
        r#"{"kind":"float_expansion64","meta":{"limbs":4,"limbs":8}}"#,
        r#"{"kind":"float_expansion64","meta":{"limbs":4},"extra":0}"#,
        r#"{"kind":"float_expansion64","kind":"float_expansion64","meta":{"limbs":4}}"#,
        r#"{"kind":"float_expansion64","meta":{"limbs":4},"meta":{"limbs":8}}"#,
        r#""big_integer""#,
        r#"{"kind":"big_integer","meta":{"bits":256}}"#,
        r#"{"kind":"big_integer","meta":{"limbs":-1}}"#,
        r#"{"kind":"big_integer","meta":{"limbs":4294967296}}"#,
        r#""u_big_integer""#,
        r#"{"kind":"u_big_integer","meta":{"bits":256}}"#,
        r#""big_decimal""#,
        r#"{"kind":"big_decimal","meta":{"limbs":2,"scale":"i64"}}"#,
    ] {
        assert!(serde_json::from_str::<DType>(text).is_err(), "{text}");
    }
}
#[test]
fn literals_preserve_native_encodings_and_reject_composite_descriptors() {
    struct Round;
    impl LiteralVisitor for Round {
        type Output = Literal;
        fn visit<T: LiteralValue>(self, value: T) -> Literal {
            value.literal()
        }
    }
    let values = [
        Literal::from(u8::MAX),
        Literal::from(i8::MIN),
        Literal::from(u16::MAX),
        Literal::from(i16::MIN),
        Literal::from(u32::MAX),
        Literal::from(i32::MIN),
        Literal::from(u64::MAX),
        Literal::from(i64::MIN),
        Literal::f32(f32::from_bits(0xffc00042)),
        Literal::f64(f64::from_bits(0x7ff8000000000042)),
        Literal::from(F16::from_bits(0x8000)),
        Literal::from(BF16::from_bits(0x7fc1)),
        Literal::from(F8E4M3FN::from_bits(0xff)),
        Literal::from(F8E5M2::from_bits(0x80)),
        Literal::from(F8E8M0FNU::from_bits(0xff)),
        Literal::from(F4E2M1FN::from_bits(15)),
    ];
    for value in values {
        assert_eq!(value.visit(Round).unwrap(), value);
        let text = serde_json::to_string(&value).unwrap();
        assert_eq!(serde_json::from_str::<Literal>(&text).unwrap(), value);
    }
    assert!(Literal::new(DType::F4E2M1FN, 16).is_err());
    assert!(Literal::from(3u32).get::<f32>().is_err());
    assert!(serde_json::from_str::<Literal>(r#"{"dtype":"u64","bits":"xyz"}"#).is_err());
    for dtype in [
        DType::FloatExpansion32 { limbs: NonZeroU32::MIN },
        DType::FloatExpansion32 {
            limbs: NonZeroU32::new(2).unwrap(),
        },
        DType::FloatExpansion32 {
            limbs: NonZeroU32::new(3).unwrap(),
        },
        DType::FloatExpansion64 {
            limbs: NonZeroU32::new(3).unwrap(),
        },
        DType::BigInteger { limbs: NonZeroU32::MIN },
        DType::BigInteger {
            limbs: NonZeroU32::new(2).unwrap(),
        },
        DType::UBigInteger { limbs: NonZeroU32::MIN },
        DType::UBigInteger {
            limbs: NonZeroU32::new(2).unwrap(),
        },
        DType::BigDecimal { limbs: NonZeroU32::MIN },
        DType::CDECIMAL128,
        DType::CDECIMAL512,
        DType::BigDecimal {
            limbs: NonZeroU32::new(2).unwrap(),
        },
    ] {
        assert_eq!(Literal::new(dtype, 0), Err(clumsy_compute::LiteralError::DType));
        assert_eq!(
            Literal { dtype, bits: 0 }.visit(Round),
            Err(clumsy_compute::LiteralError::DType)
        );
    }
}
fn roundtrip<Op: OperationConfig>(op: Op) -> Op {
    let json = serde_json::to_vec(&op.config()).unwrap();
    Op::from_config(serde_json::from_slice(&json).unwrap()).unwrap()
}
#[test]
fn operation_owned_configs_preserve_keys_parameters_and_numerical_rules() {
    use ops::{
        BinaryOp,
        TernaryOp,
        UnaryOp,
    };
    assert_eq!(ops::Add::KEY, "clumsy.math.add");
    assert_eq!(ops::Add::INPUTS.len(), 2);
    assert_eq!(roundtrip(ops::Add).scalar(2u32, 3), 5);
    assert_eq!(roundtrip(ops::Sqr).scalar(3f32), 9.);
    assert_eq!(roundtrip(ops::Fma::default()).scalar(2f32, 3., 4.), 10.);
    assert_eq!(ops::Fma::INPUTS.len(), 3);
    for policy in [ops::Policy::Full, ops::Policy::Approx] {
        for rounding in [ops::Rounding::Default, ops::Rounding::Ceil, ops::Rounding::Floor] {
            let op = ops::Div(policy, rounding);
            assert_eq!(roundtrip(op), op);
        }
    }
    let div_config = serde_json::from_str::<ops::DivConfig>(r#"{"policy":"approx"}"#).unwrap();
    let div = ops::Div::from_config(div_config).unwrap();
    assert_eq!(div, ops::Div(ops::Policy::Approx, ops::Rounding::Default));
    assert_eq!(serde_json::to_string(&div.config()).unwrap(), r#"{"policy":"approx"}"#);
    assert!(serde_json::from_str::<ops::DivConfig>(r#"{"rounding":"wrong"}"#).is_err());
    assert!(serde_json::from_str::<ops::DivConfig>(r#"{"rounding":"ceil","typo":0}"#).is_err());
    for policy in [ops::Policy::Full, ops::Policy::Approx] {
        assert_eq!(roundtrip(ops::Sqrt(policy)).0, policy);
        assert_eq!(roundtrip(ops::Rsqrt(policy)).0, policy);
        assert_eq!(
            serde_json::to_value(ops::Sqrt(policy).config()).unwrap(),
            serde_json::json!({"policy":policy})
        );
    }
    assert_eq!(
        serde_json::to_string(&ops::Fma(ops::Policy::Approx).config()).unwrap(),
        r#"{"policy":"approx"}"#
    );
    let inherited = serde_json::from_str::<ops::PolicyConfig>("{}").unwrap();
    assert_eq!(inherited.policy, ops::Policy::default());
    let div = ops::Div::from_config(serde_json::from_str::<ops::DivConfig>("{}").unwrap()).unwrap();
    assert_eq!(div, ops::Div(ops::Policy::default(), ops::Rounding::Default));
    assert_eq!(ops::Sqrt::from_config(inherited).unwrap().0, ops::Policy::default());
    assert_eq!(ops::Rsqrt::from_config(inherited).unwrap().0, ops::Policy::default());
    assert_eq!(ops::Rsqrt::VERSION, 2);
    assert_eq!(
        serde_json::from_str::<ops::PolicyConfig>(r#"{"policy":"full"}"#)
            .unwrap()
            .policy,
        ops::Policy::Full
    );
    assert_eq!(
        serde_json::from_str::<ops::PolicyConfig>(r#"{"policy":"approx"}"#)
            .unwrap()
            .policy,
        ops::Policy::Approx
    );
    assert!(serde_json::from_str::<ops::PolicyConfig>(r#"{"policy":"default"}"#).is_err());
    assert!(serde_json::from_str::<ops::PolicyConfig>(r#"{"mode":"approx"}"#).is_err());
    assert_eq!(roundtrip(ops::UMul(-0f32)).0.to_bits(), (-0f32).to_bits());
    assert_eq!(roundtrip(ops::UAdd(i64::MIN)).0, i64::MIN);
    assert_eq!(roundtrip(ops::UPowf(0.5f64)).scalar(4f64), 2.);
    assert_eq!(roundtrip(ops::UPowi(u32::MAX)).scalar(-1f32), -1.);
    assert_eq!(roundtrip(ops::UAdd(F16::from_bits(0x3c00))).0.to_bits(), 0x3c00);
    assert!(ops::UAdd::<f32>::from_config(ops::ScalarConfig { value: 3u32.into() }).is_err());
    assert!(ops::UPowf::<f32>::from_config(ops::ScalarConfig { value: 3u32.into() }).is_err());
    assert!(ops::UPowf::<f32>::from_config(ops::ScalarConfig { value: 0.5f64.into() }).is_err());
    assert!(ops::UPowf::<f64>::from_config(ops::ScalarConfig { value: 0.5f32.into() }).is_err());
    let expansion = clumsy_compute::FloatExpansion64::<3>::from(0.5);
    assert_eq!(roundtrip(ops::Log1p).scalar(expansion), expansion.log1p());
    assert_eq!(roundtrip(ops::Nroot).scalar(expansion, 17u32), expansion.nroot(17));
    assert_eq!(roundtrip(ops::Pown).scalar(expansion, -3i32), expansion.pown(-3));
    assert_eq!(ops::Atan2::INPUTS, &["y", "x"]);
    assert_eq!(ops::Nroot::INPUTS, &["input", "degree"]);
    assert_eq!(ops::Pown::KEY, "clumsy.math.pown");
    assert_eq!(ops::Log1p::VERSION, 1);
    assert_eq!(serde_json::to_string(&ops::Atan2.config()).unwrap(), "{}");
    assert!(serde_json::from_str::<<ops::Nroot as OperationConfig>::Config>(r#"{"degree":3}"#).is_err());
}

struct InspectConfig<'a> {
    calls: &'a core::cell::Cell<usize>,
    key: &'static str,
    version: u32,
    inputs: &'static [&'static str],
    outputs: &'static [&'static str],
    value: Literal,
}
impl OperationConfigVisitor for InspectConfig<'_> {
    type Output = Literal;
    fn visit<Op: OperationConfig<Config = ScalarConfig>>(self, op: Op) -> Literal {
        self.calls.set(self.calls.get() + 1);
        assert_eq!(Op::KEY, self.key);
        assert_eq!(Op::VERSION, self.version);
        assert_eq!(Op::INPUTS, self.inputs);
        assert_eq!(Op::OUTPUTS, self.outputs);
        assert_eq!(op.config().value, self.value);
        op.config().value
    }
}
fn check_family<Family: ScalarConfigFamily>(value: Literal, expected: Result<Literal, clumsy_compute::LiteralError>) {
    let calls = core::cell::Cell::new(0);
    let result = Family::from_scalar_config(
        ScalarConfig { value },
        InspectConfig {
            calls: &calls,
            key: Family::KEY,
            version: Family::VERSION,
            inputs: Family::INPUTS,
            outputs: Family::OUTPUTS,
            value,
        },
    );
    assert_eq!(result, expected, "{} {value:?}", Family::KEY);
    assert_eq!(calls.get(), usize::from(expected.is_ok()));
}
#[test]
fn scalar_families_validate_before_visiting_and_preserve_exact_configuration() {
    use clumsy_compute::LiteralError;
    for dtype in DType::ALL {
        let width = dtype.bit_width();
        let bits = if width >= 64 { u64::MAX } else { (1u64 << width) - 1 };
        let value = Literal { dtype, bits };
        let arithmetic = if matches!(
            dtype,
            DType::U24
                | DType::C64
                | DType::C128
                | DType::F8E8M0FNU
                | DType::F4E2M1FN
                | DType::FloatExpansion32 { .. }
                | DType::FloatExpansion64 { .. }
                | DType::BigInteger { .. }
                | DType::UBigInteger { .. }
                | DType::BigDecimal { .. }
                | DType::ComplexDecimal { .. }
        ) {
            Err(LiteralError::DType)
        } else {
            Ok(value)
        };
        check_family::<ops::UAdd<f32>>(value, arithmetic);
        check_family::<ops::USub<f32>>(value, arithmetic);
        check_family::<ops::UMul<f32>>(value, arithmetic);
        check_family::<ops::UDiv<f32>>(value, arithmetic);
        let wide_float = if matches!(dtype, DType::F32 | DType::F64) {
            Ok(value)
        } else {
            Err(LiteralError::DType)
        };
        check_family::<ops::UPowf<f32>>(value, wide_float);
        check_family::<ops::Elu<f32>>(value, wide_float);
    }
    for value in [Literal::f32(-0.), Literal::f64(-0.)] {
        check_family::<ops::UPowf<f32>>(value, Ok(value));
    }
    let invalid = Literal {
        dtype: DType::F32,
        bits: u64::MAX,
    };
    check_family::<ops::UAdd<f32>>(invalid, Err(LiteralError::Bits));
    check_family::<ops::UPowf<f32>>(invalid, Err(LiteralError::Bits));
    struct Failure;
    impl OperationConfigVisitor for Failure {
        type Output = Result<(), &'static str>;
        fn visit<Op: OperationConfig<Config = ScalarConfig>>(self, _: Op) -> Self::Output {
            Err("visitor result")
        }
    }
    assert_eq!(
        ops::UPowf::<f32>::from_scalar_config(ScalarConfig { value: 0.5f32.into() }, Failure),
        Ok(Err("visitor result"))
    );
}
