//! Detached diagnostics; decimal observations never pass through binary floating point.
use super::*;
use clumsy_compute::{
    BigDecimal,
    DecimalElementary,
};
use clumsy_tensor::DType;
use execution::{
    Decimal,
    decimal_number,
    decimal_values,
};

pub(super) use experiment::decimal_codec::{
    parts as decimal_parts,
    tensor_record as decimal_record,
};
pub(super) async fn scalar_report(value: &Tensor) -> Result<Value> {
    match value.dtype() {
        DType::F64 => Ok(json!(number(value).await?)),
        DType::DECIMAL512 => Ok(decimal_parts(decimal_number(value).await?)),
        _ => anyhow::bail!("scientific scalar diagnostics require F64 or DECIMAL512"),
    }
}
pub(super) async fn decimal_gradient_l2(gradient: &[Tensor]) -> Result<Decimal> {
    ensure!(
        gradient.iter().all(|tensor| tensor.dtype() == DType::DECIMAL512),
        "decimal gradient norm requires DECIMAL512 tensors"
    );
    // Ratios between valid I32-scale inputs, and their squares, can exceed I32.
    // Only the temporary exponent is widened; arithmetic still has 144 digits.
    type Wide = BigDecimal<15, i64>;
    let context = Decimal::default_context();
    let mut scale = Wide::ZERO;
    let mut sum = Wide::ONE;
    for tensor in gradient {
        for value in decimal_values(tensor).await? {
            let value = Wide::from_parts(value.coefficient(), i64::from(value.scale())).abs_with_context(&context)?;
            if value > scale {
                let ratio = scale.div_with_context(value, &context)?;
                sum = Wide::ONE.add_with_context(
                    sum.mul_with_context(ratio.mul_with_context(ratio, &context)?, &context)?,
                    &context,
                )?;
                scale = value;
            } else if value > Wide::ZERO {
                let ratio = value.div_with_context(scale, &context)?;
                sum = sum.add_with_context(ratio.mul_with_context(ratio, &context)?, &context)?;
            }
        }
    }
    if scale == Wide::ZERO {
        return Ok(Decimal::ZERO);
    }
    // The dimensionless sum is bounded by the number of inspected entries.
    let sum = Decimal::from_parts(
        sum.coefficient(),
        sum.scale().try_into().context("decimal norm accumulator scale")?,
    );
    let root = sum.sqrt_with_context(&context)?;
    let norm = scale.mul_with_context(Wide::from_parts(root.coefficient(), i64::from(root.scale())), &context)?;
    let target = norm.scale().clamp(i64::from(i32::MIN), i64::from(i32::MAX));
    let norm = norm
        .exact_rescale(target)
        .context("gradient norm exceeds DECIMAL512 range")?;
    Ok(Decimal::from_parts(norm.coefficient(), target as i32))
}
