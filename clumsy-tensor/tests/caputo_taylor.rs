use clumsy_tensor::autograd::{
    ConstantOutputs,
    TaylorRows,
    direction_coefficients,
    grad,
    taylor_graph_with,
};
use clumsy_tensor::operation::{
    creation::ones_like,
    fractional::caputo_from_taylor,
};
use clumsy_tensor::{
    DType,
    Result,
    Tensor,
};

#[clumsy_tensor::test]
async fn batched_cubic_keeps_parameter_gradients_through_both_stages() -> Result<()> {
    // Time is the leading dimension. The nonzero lower limit matters:
    // D^2.1(p t³) = 6p (t-a)^0.9 / Gamma(1.9), not 6p t^0.9 / Gamma(1.9).
    let a = 1.5;
    let h = 0.25;
    let times: [f64; 5] = std::array::from_fn(|i| a + i as f64 * h);
    let amplitudes = [2f64, -0.5];
    for (dtype, tolerance) in [(DType::F32, 2e-5), (DType::F64, 1e-12)] {
        let time = Tensor::from_slice(&times, &[5, 1])?.to_dtype(dtype).await?;
        let p = Tensor::from_slice(&amplitudes, &[1, 2])?
            .to_dtype(dtype)
            .await?
            .with_grad()?;
        let seeds = direction_coefficients(&ones_like(&time).await?, 2).await?;
        let rows = TaylorRows::new(
            taylor_graph_with(
                &[&time],
                &[&[&seeds[0], &seeds[1]]],
                ConstantOutputs::Reject,
                async |q| {
                    let cube = q[0].sqr().await?.mul(&q[0]).await?;
                    Ok(vec![cube.mul(&p).await?])
                },
            )
            .await?,
        )?;
        let y = caputo_from_taylor(&rows, 0, 0, 2.1, h).await?;
        assert_eq!(y.shape(), [5, 2]);
        assert_eq!(y.dtype(), dtype);
        let values = y.contiguous().await?.to_dtype(DType::F64).await?;
        let values = values.as_slice::<f64>()?;
        // Independent 6/Gamma(1.9) from Python math.gamma.
        let slope = times.map(|t| 6.238_524_806_085_819 * (t - a).powf(0.9));
        for (pair, factor) in values.as_chunks::<2>().0.iter().zip(slope) {
            for (&value, amplitude) in pair.iter().zip(amplitudes) {
                assert!((value - amplitude * factor).abs() < tolerance);
            }
        }
        let dp = grad(&y.sum(.., false).await?, &[&p]).await?;
        let dp = dp[0].to_dtype(DType::F64).await?;
        for &value in dp.as_slice::<f64>()?.iter() {
            assert!((value - slope.iter().sum::<f64>()).abs() < tolerance);
        }
        // The requested derivative must exist; a missing degree isn't zero.
        for invalid in [3.1, -0.5, f64::INFINITY, f64::NAN] {
            assert!(caputo_from_taylor(&rows, 0, 0, invalid, h).await.is_err());
        }
    }
    Ok(())
}
