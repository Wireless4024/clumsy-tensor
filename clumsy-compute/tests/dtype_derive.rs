#![cfg(feature = "serde")]
use clumsy_compute::ClumsyDtype;

#[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
struct Flag(bool);

#[derive(Debug, PartialEq, ClumsyDtype)]
enum Descriptor {
    U8,
    #[clumsy_dtype(rename = "f8_e4m3fn")]
    F8E4M3FN,
    FloatExpansion64 {
        limbs: u32,
    },
    BigInteger {
        bits: u32,
    },
    #[clumsy_dtype(rename = "bit_flag")]
    Flags {
        bits: Flag,
    },
}

#[test]
fn each_variant_owns_its_wire_name_and_metadata_schema() {
    for (value, text) in [
        (Descriptor::U8, r#""u8""#),
        (Descriptor::F8E4M3FN, r#""f8_e4m3fn""#),
        (
            Descriptor::FloatExpansion64 { limbs: 3 },
            r#"{"kind":"float_expansion64","meta":{"limbs":3}}"#,
        ),
        (
            Descriptor::BigInteger { bits: 256 },
            r#"{"kind":"big_integer","meta":{"bits":256}}"#,
        ),
        (
            Descriptor::Flags { bits: Flag(true) },
            r#"{"kind":"bit_flag","meta":{"bits":true}}"#,
        ),
    ] {
        assert_eq!(serde_json::to_string(&value).unwrap(), text);
        assert_eq!(serde_json::from_str::<Descriptor>(text).unwrap(), value);
        assert_eq!(
            serde_json::from_value::<Descriptor>(serde_json::to_value(&value).unwrap()).unwrap(),
            value
        );
    }
    #[derive(Debug, PartialEq, ClumsyDtype)]
    enum NativeOnly {
        U8,
    }
    assert_eq!(serde_json::from_str::<NativeOnly>(r#""u8""#).unwrap(), NativeOnly::U8);
    assert_eq!(serde_json::to_string(&NativeOnly::U8).unwrap(), r#""u8""#);
}

#[test]
fn metadata_first_is_selected_by_the_deriving_crates_alloc_feature() {
    for (value, text) in [
        (
            Descriptor::FloatExpansion64 { limbs: 3 },
            r#"{"meta":{"limbs":3},"kind":"float_expansion64"}"#,
        ),
        (
            Descriptor::BigInteger { bits: 256 },
            r#"{"meta":{"bits":256},"kind":"big_integer"}"#,
        ),
        (
            Descriptor::Flags { bits: Flag(true) },
            r#"{"meta":{"bits":true},"kind":"bit_flag"}"#,
        ),
    ] {
        let decoded = serde_json::from_str::<Descriptor>(text);
        if cfg!(feature = "alloc") {
            assert_eq!(decoded.unwrap(), value);
        } else {
            assert!(decoded.unwrap_err().to_string().contains("must precede \"meta\""));
        }
    }
}

#[test]
fn heterogeneous_payloads_do_not_accept_another_variants_schema() {
    for text in [
        r#"{"kind":"float_expansion64","meta":{"bits":256}}"#,
        r#"{"kind":"big_integer","meta":{"limbs":4}}"#,
        r#"{"kind":"big_integer","meta":{"bits":true}}"#,
        r#"{"kind":"bit_flag","meta":{"bits":256}}"#,
        r#"{"kind":"big_integer","meta":{"bits":256,"extra":0}}"#,
        r#"{"kind":"big_integer","kind":"big_integer","meta":{"bits":256}}"#,
        r#"{"kind":"big_integer","meta":{"bits":256},"meta":{"bits":128}}"#,
        r#"{"kind":"big_integer"}"#,
        r#"{"kind":"u8","meta":{}}"#,
        r#""big_integer""#,
    ] {
        assert!(serde_json::from_str::<Descriptor>(text).is_err(), "{text}");
    }
}
