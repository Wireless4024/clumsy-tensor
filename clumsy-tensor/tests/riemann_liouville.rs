use clumsy_tensor::autograd::{
    ConstantOutputs,
    vjp,
};
use clumsy_tensor::operation::fractional::riemann_liouville;
use clumsy_tensor::{
    DType,
    Result,
    Tensor,
};

#[clumsy_tensor::test]
async fn left_endpoints_and_sample_gradients_on_a_middle_axis() -> Result<()> {
    // For beta=2 and h=1/2 integrate (t-s) over each interval. The taps
    // are 1/8, 3/8, 5/8. The final sample in each history is never used.
    let data = [1f64, 0., 0., 1., 0., 0., 9., 9., 0., 2., 0., -1., 1., 1., 8., 8.];
    let expected = [0., 0., 1., 0., 3., 1., 5., 3., 0., 0., 0., 2., 0., 5., 1., 8.];
    for (dtype, tolerance) in [(DType::F32, 2e-6), (DType::F64, 4e-15)] {
        let x = Tensor::from_slice(&data, &[2, 4, 2])?
            .to_dtype(dtype)
            .await?
            .with_grad()?;
        let y = riemann_liouville(&x, -2, 2., 0.5).await?;
        assert_eq!(y.shape(), x.shape());
        assert_eq!(y.dtype(), dtype);
        let y_values = y.contiguous().await?.to_dtype(DType::F64).await?;
        for (&value, numerator) in y_values.as_slice::<f64>()?.iter().zip(expected) {
            assert!((value - numerator / 8.).abs() < tolerance);
        }

        // Sum one history. Each left sample's total influence is the integral
        // of a unit step over its remaining duration, duration² / 2.
        let mut seed = [0f64; 16];
        for i in [9, 11, 13, 15] {
            seed[i] = 1.;
        }
        let seed = Tensor::from_slice(&seed, &x.shape())?.to_dtype(dtype).await?;
        let dx = vjp(&[(&y, &seed)], &[&x], ConstantOutputs::Reject).await?;
        let dx = dx[0].contiguous().await?.to_dtype(DType::F64).await?;
        let mut reference = [0.; 16];
        reference[9] = 9. / 8.;
        reference[11] = 4. / 8.;
        reference[13] = 1. / 8.;
        for (&actual, expected) in dx.as_slice::<f64>()?.iter().zip(reference) {
            assert!((actual - expected).abs() < tolerance);
        }
    }
    Ok(())
}

#[clumsy_tensor::test]
async fn positive_order_and_finite_weights() -> Result<()> {
    let x = Tensor::from_slice(&[1f32; 3], &[3])?;
    for beta in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(riemann_liouville(&x, 0, beta, 1.).await.is_err());
    }
    // h²/2 fits F32 but the next weight, 3 h²/2, overflows.
    assert!(riemann_liouville(&x, 0, 2., 2e19).await.is_err());
    Ok(())
}
