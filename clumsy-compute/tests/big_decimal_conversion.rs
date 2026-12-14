use clumsy_compute::{
    BigDecimal,
    BigInteger,
    Cast,
    DecimalCastError,
};
#[path = "support/big_decimal_conversion_fixtures.rs"]
mod fixtures;
macro_rules! width {
    ($module:ident,$limbs:literal) => {
        mod $module {
            use super::*;
            type Decimal = BigDecimal<$limbs>;

            #[test]
            fn decimal_binary_conversions_match_mpfr() {
                for (bits, expected) in fixtures::imports32::<$limbs>() {
                    let actual = f32::from_bits(bits).try_conv::<Decimal>().unwrap();
                    assert_eq!(actual.coefficient(), expected.coefficient());
                    assert_eq!(actual.scale(), expected.scale());
                    assert_eq!(
                        actual.conv::<f32>().to_bits(),
                        if bits << 1 == 0 { 0 } else { bits }
                    );
                }
                for (bits, expected) in fixtures::imports64::<$limbs>() {
                    let actual = f64::from_bits(bits).try_conv::<Decimal>().unwrap();
                    assert_eq!(actual.coefficient(), expected.coefficient());
                    assert_eq!(actual.scale(), expected.scale());
                    assert_eq!(
                        actual.conv::<f64>().to_bits(),
                        if bits << 1 == 0 { 0 } else { bits }
                    );
                }
                for (value, f32_bits, f64_bits) in fixtures::exports::<$limbs>() {
                    assert_eq!(value.conv::<f32>().to_bits(), f32_bits, "{value:?} to f32");
                    assert_eq!(value.conv::<f64>().to_bits(), f64_bits, "{value:?} to f64");
                }
            }
            #[test]
            fn decimal_conversion_special_values_and_extreme_scales() {
                for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                    assert_eq!(value.try_conv::<Decimal>(), Err(DecimalCastError::NonFinite));
                }
                for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    assert_eq!(value.try_conv::<Decimal>(), Err(DecimalCastError::NonFinite));
                }
                for scale in [i32::MIN, i32::MAX] {
                    assert_eq!(
                        Decimal::from_parts(BigInteger::ZERO, scale)
                            .conv::<f64>()
                            .to_bits(),
                        0
                    );
                }
                for sign in [1i32, -1] {
                    let large = Decimal::from_parts(BigInteger::from(sign), i32::MIN);
                    let tiny = Decimal::from_parts(BigInteger::from(sign), i32::MAX);
                    assert_eq!(
                        large.conv::<f64>(),
                        if sign < 0 {
                            f64::NEG_INFINITY
                        } else {
                            f64::INFINITY
                        }
                    );
                    assert_eq!(tiny.conv::<f64>().to_bits(), if sign < 0 { 1 << 63 } else { 0 });
                    assert_eq!(tiny.conv::<f32>().to_bits(), if sign < 0 { 1 << 31 } else { 0 });
                }
            }
        }
    };
}
width!(decimal128, 3);
width!(decimal512, 15);
