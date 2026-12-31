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
            fn integer_casts_require_exact_values_in_range() {
                for value in [i64::MIN, -1, 0, i64::MAX] {
                    assert_eq!(value.conv::<Decimal>().try_conv::<i64>(), Ok(value));
                }
                assert_eq!(u64::MAX.conv::<Decimal>().try_conv::<u64>(), Ok(u64::MAX));
                assert_eq!("127.00".parse::<Decimal>().unwrap().try_conv::<i8>(), Ok(127));
                assert_eq!(
                    Decimal::from_parts(BigInteger::from(-1), -2).try_conv::<i8>(),
                    Ok(-100)
                );
                assert_eq!(
                    128u8.conv::<Decimal>().try_conv::<i8>(),
                    Err(DecimalCastError::Overflow)
                );
                assert_eq!(
                    (-1i8).conv::<Decimal>().try_conv::<u64>(),
                    Err(DecimalCastError::Overflow)
                );
                let too_large = "18446744073709551616".parse::<Decimal>().unwrap();
                assert_eq!(too_large.try_conv::<u64>(), Err(DecimalCastError::Overflow));
                let tiny = Decimal::from_parts(BigInteger::from(1), i32::MAX);
                let huge = Decimal::from_parts(BigInteger::from(1), i32::MIN);
                assert_eq!(tiny.try_conv::<u32>(), Err(DecimalCastError::Fractional));
                assert_eq!(huge.try_conv::<u32>(), Err(DecimalCastError::Overflow));
            }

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

#[test]
fn width_casts_preserve_parts_or_round_half_even() {
    type Narrow = BigDecimal<3>;
    type Wide = BigDecimal<15>;
    // More than the 28 digits of the narrow arithmetic context still fit in storage.
    let raw = "-123456789012345678901234567.80".parse::<Narrow>().unwrap();
    let wide = raw.conv::<Wide>();
    assert_eq!(wide.scale(), raw.scale());
    assert_eq!(wide.coefficient(), BigInteger::from(-12345678901234567890123456780i128));
    for (input, expected) in [
        ("1.0000000000000000000000000005", "1"),
        ("-1.0000000000000000000000000015", "-1.000000000000000000000000002"),
        ("1.00000000000000000000000000051", "1.000000000000000000000000001"),
        ("9.9999999999999999999999999995", "10"),
    ] {
        let value = input.parse::<Wide>().unwrap();
        assert_eq!(value.try_conv::<Narrow>(), Ok(expected.parse().unwrap()));
    }
    let overflow = Wide::from_parts(BigInteger::from(10i128.pow(30)), i32::MIN);
    assert_eq!(overflow.try_conv::<Narrow>(), Err(DecimalCastError::Overflow));
}
