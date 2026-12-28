use clumsy_tensor::autograd::{
    ConstantOutputs,
    vjp,
};
use clumsy_tensor::operation::fractional::caputo_l1;
use clumsy_tensor::{
    DType,
    Result,
    Tensor,
};
use std::f64::consts::PI;

#[clumsy_tensor::test]
async fn quadratic_converges_at_fixed_times() -> Result<()> {
    // D^alpha t² = 2 t^(2-alpha) / Gamma(3-alpha). The second coefficient
    // is 2 / Gamma(2.2), evaluated independently with Python's math.gamma.
    for (alpha, coefficient) in [(0.5, 8.0 / (3.0 * PI.sqrt())), (0.8, 1.815_207_368_430_560_7)] {
        let mut previous = [f64::INFINITY; 2];
        for n in [8, 32, 128] {
            let h = 1.0 / n as f64;
            let samples = Tensor::from_vec((0..=n).map(|i| (i as f64 * h).powi(2)).collect(), &[n + 1])?;
            let output = caputo_l1(&samples, 0, alpha, h).await?;
            let values = output.as_slice::<f64>()?;
            assert_eq!(values[0], 0.0);
            for (last, i) in previous.iter_mut().zip([n / 2, n]) {
                let t = i as f64 * h;
                let error = (values[i] - coefficient * t.powf(2.0 - alpha)).abs();
                assert!(
                    error < *last / 4.0 && error < h.powf(2.0 - alpha),
                    "alpha={alpha} t={t} n={n} error={error}"
                );
                *last = error;
            }
        }
    }
    Ok(())
}

#[clumsy_tensor::test]
async fn batched_ramps_and_sample_gradients_on_middle_axis() -> Result<()> {
    // One constant, one ramp, one delayed ramp, one falling ramp. With h=1/4,
    // a unit rise per sample contributes 4 sqrt(n/pi) after n intervals.
    let data = [5., 1., 5., 2., 5., 3., 5., 4., 2., 9., 2., 7., 3., 5., 4., 3.];
    let scale = 4.0 / PI.sqrt();
    let r2 = 2f64.sqrt();
    let r3 = 3f64.sqrt();
    let expected = [
        0.,
        0.,
        0.,
        1.,
        0.,
        r2,
        0.,
        r3,
        0.,
        0.,
        0.,
        -2.,
        1.,
        -2. * r2,
        r2,
        -2. * r3,
    ];
    for (dtype, tolerance) in [(DType::F32, 2e-6), (DType::F64, 4e-15)] {
        let x = Tensor::from_slice(&data, &[2, 4, 2])?
            .to_dtype(dtype)
            .await?
            .with_grad()?;
        let y = caputo_l1(&x, -2, 0.5, 0.25).await?;
        assert_eq!(y.shape(), x.shape());
        assert_eq!(y.dtype(), dtype);
        let values = y.contiguous().await?.to_dtype(DType::F64).await?;
        for (&actual, factor) in values.as_slice::<f64>()?.iter().zip(expected) {
            assert!((actual - scale * factor).abs() < tolerance);
        }

        // Seed only the delayed ramp. Integrating each interval's slope over
        // all remaining endpoints telescopes to sqrt(remaining intervals).
        let mut seed = [0f64; 16];
        for i in [8, 10, 12, 14] {
            seed[i] = 1.0;
        }
        let seed = Tensor::from_slice(&seed, &x.shape())?.to_dtype(dtype).await?;
        let dx = vjp(&[(&y, &seed)], &[&x], ConstantOutputs::Reject).await?;
        let dx = dx[0].contiguous().await?.to_dtype(DType::F64).await?;
        let mut reference = [0.0; 16];
        for (i, factor) in [8, 10, 12, 14].into_iter().zip([-r3, r3 - r2, r2 - 1., 1.]) {
            reference[i] = scale * factor;
        }
        for (&actual, expected) in dx.as_slice::<f64>()?.iter().zip(reference) {
            assert!((actual - expected).abs() < tolerance);
        }
    }
    Ok(())
}

#[clumsy_tensor::test]
async fn a_single_sample_has_an_empty_history() -> Result<()> {
    let x = Tensor::from_slice(&[9f64], &[1])?.with_grad()?;
    let y = caputo_l1(&x, 0, 0.5, 1.0).await?;
    assert_eq!(&*y.as_slice::<f64>()?, &[0.0]);
    let seed = Tensor::from_slice(&[1f64], &[1])?;
    let dx = vjp(&[(&y, &seed)], &[&x], ConstantOutputs::Reject).await?;
    assert_eq!(&*dx[0].as_slice::<f64>()?, &[0.0]);
    Ok(())
}

#[clumsy_tensor::test]
async fn near_integer_order_retains_the_older_interval() -> Result<()> {
    let x = Tensor::from_slice(&[0f64, 1., 1.], &[3])?;
    let beta = f64::EPSILON / 2.;
    let y = caputo_l1(&x, 0, 1. - beta, 1.).await?;
    // 2^beta - 1 rounds to zero if the power is rounded before subtraction.
    let expected = beta * std::f64::consts::LN_2;
    assert!((y.as_slice::<f64>()?[2] / expected - 1.).abs() < 1e-14);
    Ok(())
}

#[clumsy_tensor::test]
async fn invalid_grid_and_domain() -> Result<()> {
    let x = Tensor::from_slice(&[0f32, 1.], &[2])?;
    for alpha in [-1., 0., 1., 1.5, f64::NAN, f64::INFINITY] {
        assert!(caputo_l1(&x, 0, alpha, 1.).await.is_err());
    }
    for h in [-1., 0., f64::NAN, f64::INFINITY, 1e-120, 1e120] {
        assert!(caputo_l1(&x, 0, 0.5, h).await.is_err());
    }
    assert!(caputo_l1(&x, 1, 0.5, 1.).await.is_err());
    assert!(
        caputo_l1(&Tensor::from_slice(&[0i32], &[1])?, 0, 0.5, 1.)
            .await
            .is_err()
    );
    let empty = Tensor::from_slice::<f64>(&[], &[0, 3])?;
    assert!(caputo_l1(&empty, 0, 0.5, 1.).await.is_err());
    assert_eq!(caputo_l1(&empty, 1, 0.5, 1.).await?.shape(), [0, 3]);
    Ok(())
}
