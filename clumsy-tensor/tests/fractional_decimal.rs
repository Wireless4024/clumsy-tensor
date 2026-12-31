use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
use clumsy_tensor::autograd::{
    ConstantOutputs,
    TaylorRows,
    grad,
    jvp,
};
use clumsy_tensor::operation::{
    creation::ScalarValue,
    fractional::{
        caputo_from_taylor,
        caputo_l1,
        riemann_liouville,
    },
};
use clumsy_tensor::{
    Complex,
    Result,
    Tensor,
    TensorElement,
};

async fn near_integer<const N: usize>() -> Result<()>
where
    BigDecimal<N>: ScalarValue,
    Complex<BigDecimal<N>>: TensorElement,
{
    let zero = BigDecimal::<N>::ZERO;
    let one = BigDecimal::ONE;
    let two = BigDecimal::TWO;
    let p = BigDecimal::<N>::max_precision() as i32;
    let epsilon = BigDecimal::from_parts(BigInteger::ONE, p);
    let z = Complex::new;
    let step = z(one, -two);
    let x = Tensor::from_slice(&[z(zero, zero), step, step], &[3, 1])?.broadcast_as(&[3, 2])?;
    let y = caputo_l1(&x, 0, one - epsilon, one).await?;
    assert_eq!(y.shape(), x.shape());
    assert_eq!(y.get::<Complex<BigDecimal<N>>>(&[0, 0])?, z(zero, zero));
    // (2^epsilon - 1) / Gamma(1 + epsilon) = epsilon ln(2) + O(epsilon²).
    // Direct subtraction after rounding the power would lose this whole tap.
    let tail = y.get::<Complex<BigDecimal<N>>>(&[2, 1])?;
    // Python Decimal.ln(2) at 175 digits; compare in the tested width.
    let ln_two = concat!(
        "0.693147180559945309417232121458176568075500134360255254120680009493393621969694",
        "715605863326996418687542001481020570685733685520235758130557032670751635"
    );
    let reference = ln_two[..p as usize + 2].parse::<BigDecimal<N>>()?;
    assert!((tail.re / epsilon - reference).abs() < BigDecimal::from_parts(BigInteger::ONE, p - 2));
    assert_eq!(tail.im, -two * tail.re);

    // The Taylor rows of t² at 0 and 1. Just above two, L1 differentiates
    // the constant second derivative instead of returning it unchanged.
    let row = |pair: [BigDecimal<N>; 2]| Tensor::from_slice(&pair, &[2]).map(|x| vec![x]);
    let rows = TaylorRows::new(vec![row([zero, one])?, row([zero, two])?, row([one, one])?])?;
    let order = two + BigDecimal::from_parts(BigInteger::ONE, p - 1);
    let ordinary = caputo_from_taylor(&rows, 0, 0, two, one).await?;
    assert_eq!(ordinary.as_slice::<BigDecimal<N>>()?, [two, two]);
    let fractional = caputo_from_taylor(&rows, 0, 0, order, one).await?;
    assert_eq!(fractional.as_slice::<BigDecimal<N>>()?, [zero, zero]);
    assert!(caputo_from_taylor(&rows, 0, 0, two, zero).await.is_err());
    Ok(())
}

#[clumsy_tensor::test]
async fn order_split_and_complex_memory_keep_the_final_digit() -> Result<()> {
    near_integer::<3>().await?;
    near_integer::<15>().await
}

async fn integral<const N: usize>(imported_tenth: &str) -> Result<()>
where
    BigDecimal<N>: ScalarValue,
{
    let zero = BigDecimal::<N>::ZERO;
    let one = BigDecimal::ONE;
    let two = BigDecimal::TWO;
    let p = BigDecimal::<N>::max_precision() as i32;
    let h = one + BigDecimal::from_parts(BigInteger::ONE, p - 1);
    let x = Tensor::from_slice(&[one, two, zero], &[3])?.with_grad()?;
    let y = riemann_liouville(&x, 0, one, h).await?;
    assert_eq!(y.as_slice::<BigDecimal<N>>()?, [zero, h, (one + two) * h]);
    let dx = grad(&y.sum(.., false).await?, &[&x]).await?;
    assert_eq!(
        dx[0].contiguous().await?.as_slice::<BigDecimal<N>>()?,
        [two * h, h, zero]
    );
    let direction = Tensor::from_slice(&[one; 3], &[3])?;
    let dy = jvp(&[&y], &[&x], &[&direction], ConstantOutputs::Reject).await?;
    assert_eq!(dy[0].as_slice::<BigDecimal<N>>()?, [zero, h, two * h]);
    // The first unit sample integrates to the spacing itself. Import the
    // stored binary value of 0.1, not the shorter decimal spelling.
    let imported = riemann_liouville(&x, 0, one, 0.1f64).await?;
    assert_eq!(
        imported.get::<BigDecimal<N>>(&[1])?,
        imported_tenth.parse::<BigDecimal<N>>()?
    );
    assert!(riemann_liouville(&x, 0, zero, h).await.is_err());
    assert!(riemann_liouville(&x, 0, one, f64::INFINITY).await.is_err());
    Ok(())
}

#[clumsy_tensor::test]
async fn integral_and_sample_derivatives_keep_exact_spacing() -> Result<()> {
    integral::<3>("0.1000000000000000055511151231").await?;
    integral::<15>("0.1000000000000000055511151231257827021181583404541015625").await
}
