use clumsy_compute::{
    BigDecimal,
    RoundingMode,
    Scalar,
};
use clumsy_tensor::{
    DType,
    Result,
    Tensor,
};
#[test]
fn named_decimal_widths_include_the_scale() {
    assert_eq!(BigDecimal::<3>::DTYPE, DType::DECIMAL128);
    assert_eq!(BigDecimal::<15>::DTYPE, DType::DECIMAL512);
    assert_eq!(size_of::<BigDecimal<3>>(), 16);
    assert_eq!(size_of::<BigDecimal<15>>(), 64);
    assert_eq!(DType::DECIMAL128.bit_width(), 128);
    assert_eq!(DType::DECIMAL512.bit_width(), 512);
    assert_eq!(align_of::<BigDecimal<3>>(), 4);
    assert_eq!(align_of::<BigDecimal<15>>(), 4);
    assert_eq!(BigDecimal::<3>::default_context().precision(), 28);
    assert_eq!(BigDecimal::<15>::default_context().precision(), 144);
    assert_eq!(BigDecimal::<3>::default_context().rounding(), RoundingMode::HalfEven);
    assert_eq!(BigDecimal::<15>::default_context().rounding(), RoundingMode::HalfEven);
}
#[clumsy_compute_macros::test]
async fn decimal128_cpu_arithmetic() -> Result<()> {
    type Decimal = BigDecimal<3>;
    let source = Tensor::from_slice(&[Decimal::ONE, Decimal::TWO], &[2])?;
    let output = source.sqr().await?;
    assert_eq!(
        &*output.as_slice::<Decimal>()?,
        &[Decimal::ONE, Decimal::TWO * Decimal::TWO]
    );
    Ok(())
}
