use clumsy_compute::{
    BigDecimal,
    BigInteger,
    DecimalCastError,
};
use clumsy_tensor::{
    Complex,
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorElement,
    TensorError,
    bytes,
    capture,
};

async fn arithmetic<const N: usize>() -> Result<()>
where
    BigDecimal<N>: TensorElement,
    Complex<BigDecimal<N>>: TensorElement,
{
    let z = Complex::<BigDecimal<N>>::new;
    let value = BigDecimal::<N>::from_parts;
    let zero = BigDecimal::<N>::ZERO;
    let k = BigDecimal::<N>::max_precision() as i32 - 1;
    let t = (0..k).fold(BigInteger::ONE, |x, _| x * BigInteger::TEN);
    // r = 1 + 10^-k. A binary intermediary would lose the last digit.
    let r = |n: i32| value((t + BigInteger::ONE) * BigInteger::from(n), k);
    let pairs = Tensor::from_slice(&[zero, zero, r(3), r(4), zero, zero, r(-4), r(3)], &[4, 2])?;
    let view = pairs.view(DynLayout::strided(&[2, 2], &[4, 1])?, 2)?;
    let x = view.view_as_complex()?;
    assert_eq!(x.shape(), [2]);
    assert!(x.shares_storage(&pairs));
    assert!(x.view_as_real()?.shares_storage(&pairs));
    assert_eq!(x.real()?.get::<BigDecimal<N>>(&[1])?, r(-4));
    assert_eq!(x.imag()?.get::<BigDecimal<N>>(&[0])?, r(4));
    assert!(view.with_grad()?.view_as_complex().is_err());
    assert!(x.with_grad().is_err());

    let dense = x.contiguous().await?;
    let expected = [z(r(3), r(4)), z(r(-4), r(3))];
    assert_eq!(dense.as_slice::<Complex<BigDecimal<N>>>()?, expected);
    let encoded = bytes::to_le_bytes(&x).await?;
    assert_eq!(encoded, bytes::to_le_bytes(&view).await?);
    let copy = bytes::from_le_bytes(&encoded, x.dtype(), &[2], &Device::Cpu).await?;
    assert_eq!(copy.as_slice::<Complex<BigDecimal<N>>>()?, expected);
    assert_eq!(
        copy.view_as_real()?.as_slice::<BigDecimal<N>>()?,
        [r(3), r(4), r(-4), r(3)]
    );
    assert_eq!(x.eq(&dense).await?.as_slice::<u8>()?, [1, 1]);
    assert_eq!(x.abs().await?.as_slice::<BigDecimal<N>>()?, [r(5); 2]);
    // 25r² rounds to 25 + 50/t at this precision.
    let squared = value(
        BigInteger::from(25) * (t / BigInteger::TEN) + BigInteger::from(5),
        k - 1,
    );
    assert_eq!(x.abs_squared().await?.as_slice::<BigDecimal<N>>()?, [squared; 2]);
    let conj = x.conj().await?;
    assert_eq!(
        conj.as_slice::<Complex<BigDecimal<N>>>()?,
        [z(r(3), r(-4)), z(r(-4), r(-3))]
    );
    assert_eq!(
        x.mul(&conj).await?.as_slice::<Complex<BigDecimal<N>>>()?,
        [z(squared, zero); 2]
    );
    assert_eq!(
        x.div(&dense).await?.as_slice::<Complex<BigDecimal<N>>>()?,
        [z(BigDecimal::ONE, zero); 2]
    );

    let real = Tensor::from_slice(&[r(1)], &[])?;
    let first = |y: Tensor| y.get::<Complex<BigDecimal<N>>>(&[0]);
    assert_eq!(first(x.add(&real).await?)?, z(r(4), r(4)));
    assert_eq!(first(real.add(&x).await?)?, z(r(4), r(4)));
    assert_eq!(first(x.sub(&real).await?)?, z(r(2), r(4)));
    assert_eq!(first(real.sub(&x).await?)?, z(r(-2), r(-4)));
    let two = Tensor::from_slice(&[BigDecimal::<N>::TWO], &[])?;
    assert_eq!(first(x.mul(&two).await?)?, z(r(6), r(8)));
    assert_eq!(first(two.mul(&x).await?)?, z(r(6), r(8)));
    assert_eq!(
        first(x.div(&real).await?)?,
        z(value(BigInteger::from(3), 0), value(BigInteger::from(4), 0))
    );
    assert_eq!(
        first(real.div(&x).await?)?,
        z(value(BigInteger::from(12), 2), value(BigInteger::from(-16), 2))
    );
    assert!(x.add(&Tensor::from_slice(&[1f64], &[])?).await.is_err());
    assert!(x.mul(&real.with_grad()?).await.is_err());

    assert_eq!(
        x.sum(.., false).await?.get::<Complex<BigDecimal<N>>>(&[])?,
        z(r(-1), r(7))
    );
    let large = value(BigInteger::ONE, -k - 1);
    let cancellation =
        Tensor::from_slice(&[z(large, -large), z(r(1), r(2)), z(-large, large)], &[3])?.broadcast_as(&[2, 3])?;
    assert_eq!(
        cancellation.sum(1, true).await?.as_slice::<Complex<BigDecimal<N>>>()?,
        [z(r(1), r(2)); 2]
    );
    let empty = Tensor::from_slice::<BigDecimal<N>>(&[], &[0, 2, 2])?.view_as_complex()?;
    assert_eq!(
        empty.sum(0, false).await?.as_slice::<Complex<BigDecimal<N>>>()?,
        [z(zero, zero); 2]
    );
    assert!(capture::with_capture(x.sum(.., false)).await.is_err());
    Ok(())
}

#[clumsy_tensor::test]
async fn decimal_pairs_preserve_component_precision() -> Result<()> {
    arithmetic::<3>().await?;
    arithmetic::<15>().await
}

type Short = BigDecimal<3>;
type Wide = BigDecimal<15>;

#[clumsy_tensor::test]
async fn checked_pairs_fail_at_the_first_logical_element_and_recover() -> Result<()> {
    let c = Complex::<f64>::new;
    // The first nonfinite element in storage is 2, but after transposing,
    // the infinity in the imaginary part at storage index 3 comes first.
    let source = Tensor::from_slice(
        &[
            c(0.1, -0.),
            c(1., 0.),
            c(f64::NAN, 1.),
            c(3., f64::INFINITY),
            c(0., 1.),
            c(2., 3.),
        ],
        &[2, 3],
    )?
    .transpose(0, 1)?;
    for target in [DType::CDECIMAL128, DType::CDECIMAL512] {
        let error = source.to_dtype(target).await.unwrap_err();
        assert_eq!(
            error.downcast_ref::<TensorError>(),
            Some(&TensorError::DecimalCast {
                from: DType::C128,
                to: target,
                index: 1,
                reason: DecimalCastError::NonFinite,
            })
        );
        let valid = source.narrow(0, 0, 1)?.narrow(1, 0, 1)?.to_dtype(target).await?;
        match target {
            DType::CDECIMAL128 => assert_eq!(
                valid.get::<Complex<Short>>(&[0, 0])?,
                Complex::new("0.1000000000000000055511151231".parse()?, Short::ZERO)
            ),
            _ => assert_eq!(
                valid.get::<Complex<Wide>>(&[0, 0])?,
                Complex::new(
                    "0.1000000000000000055511151231257827021181583404541015625".parse()?,
                    Wide::ZERO
                )
            ),
        }
        let back = valid.to_dtype(DType::C128).await?.get::<Complex<f64>>(&[0, 0])?;
        assert_eq!(back.re, 0.1);
        assert_eq!(back.im.to_bits(), 0);
        let float = Tensor::from_slice(&[Complex::new(-1.25f32, f32::from_bits(1))], &[])?;
        let converted = float.to_dtype(target).await?.to_dtype(DType::C64).await?;
        assert_eq!(converted.get::<Complex<f32>>(&[])?, float.get::<Complex<f32>>(&[])?);
        assert!(valid.to_dtype(DType::F64).await.is_err());
        assert!(capture::with_capture(float.to_dtype(target)).await.is_err());
    }
    Ok(())
}

#[clumsy_tensor::test]
async fn width_conversion_rounds_each_component_without_binary_staging() -> Result<()> {
    let value = Complex::new(
        "1.0000000000000000000000000015".parse::<Wide>()?,
        "-1.0000000000000000000000000025".parse()?,
    );
    let overflow = Wide::from_parts(BigInteger::from(10i128.pow(30)), i32::MIN);
    let x = Tensor::from_slice(&[value, Complex::new(Wide::ZERO, overflow)], &[2])?;
    let error = x.to_dtype(DType::CDECIMAL128).await.unwrap_err();
    assert_eq!(
        error.downcast_ref::<TensorError>(),
        Some(&TensorError::DecimalCast {
            from: DType::CDECIMAL512,
            to: DType::CDECIMAL128,
            index: 1,
            reason: DecimalCastError::Overflow,
        })
    );
    let narrow = x.narrow(0, 0, 1)?.to_dtype(DType::CDECIMAL128).await?;
    let expected = "1.000000000000000000000000002";
    let short = expected.parse::<Short>()?;
    assert_eq!(narrow.get::<Complex<Short>>(&[0])?, Complex::new(short, -short));
    let wide = expected.parse::<Wide>()?;
    assert_eq!(
        narrow.to_dtype(DType::CDECIMAL512).await?.get::<Complex<Wide>>(&[0])?,
        Complex::new(wide, -wide)
    );
    Ok(())
}
