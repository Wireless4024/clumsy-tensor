//! Row accuracy against wider arithmetic, independent of another F32 reduction.
use clumsy_tensor::operation::normalization::{
    layer_norm,
    rms_norm,
};
use clumsy_tensor::{
    Device,
    Result,
    Tensor,
};

async fn check(device: &Device) -> Result<()> {
    for (rows, cols) in [(1usize, 2048usize), (5, 257), (17, 33), (4097, 33)] {
        let x = (0..rows * cols)
            .map(|i| {
                if i % cols == 0 {
                    64.
                } else {
                    ((i * 17 % 127) as f32 - 63.) / 64.
                }
            })
            .collect::<Vec<_>>();
        let weight = Tensor::from_slice_on(&vec![1f32; cols], &[cols], device).await?;
        let input = Tensor::from_slice_on(&x, &[rows, cols], device).await?;
        let out = rms_norm(&input, &weight, 1e-5).await?.to_device(&Device::Cpu).await?;
        let mut max_scaled = 0f64;
        for (input, actual) in x.chunks(cols).zip(out.as_slice::<f32>()?.chunks(cols)) {
            let denominator =
                (input.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / cols as f64 + 1e-5f32 as f64).sqrt();
            for (&x, &actual) in input.iter().zip(actual) {
                let expected = x as f64 / denominator;
                let error = (actual as f64 - expected).abs() / expected.abs().max(1.);
                max_scaled = max_scaled.max(error);
                assert!(
                    error <= 8e-7,
                    "RMS rows={rows} cols={cols}: {actual} != {expected}, scaled={error}"
                );
            }
        }
        println!("ROW_ACCURACY RMS {device:?} rows={rows} cols={cols} max_scaled={max_scaled:.12e}");
    }
    // One-pass Welford on large-offset, small-variance F32 rows is compared
    // diagnostically against FP64. No alternate normalization algorithm is selected.
    let cols = 2048;
    let x = (0..cols)
        .map(|i| 4096. + ((i % 8) as f32 - 3.5) * 0.25)
        .collect::<Vec<_>>();
    let input = Tensor::from_slice_on(&x, &[1, cols], device).await?;
    let w = Tensor::from_slice_on(&vec![1f32; cols], &[cols], device).await?;
    let b = Tensor::from_slice_on(&vec![0f32; cols], &[cols], device).await?;
    let actual = layer_norm(&input, &w, &b, 1e-5).await?.to_device(&Device::Cpu).await?;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
    let denominator = (x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / cols as f64 + 1e-5f32 as f64).sqrt();
    let mut max_scaled = 0f64;
    for (&x, &actual) in x.iter().zip(actual.as_slice::<f32>()?.iter()) {
        let expected = (x as f64 - mean) / denominator;
        assert!(actual.is_finite(), "LayerNorm {device:?}: nonfinite output");
        let error = (actual as f64 - expected).abs() / expected.abs().max(1.);
        max_scaled = max_scaled.max(error);
    }
    println!("ROW_ACCURACY LayerNorm {device:?} max_scaled={max_scaled:.12e}");
    let mut logits = vec![-16f32; cols];
    logits[0] = 0.;
    let input = Tensor::from_slice_on(&logits, &[1, cols], device).await?;
    let actual = input.softmax_last_dim().await?.to_device(&Device::Cpu).await?;
    let expected = 1. / (1. + (cols - 1) as f64 * (-16f64).exp());
    assert!(
        (actual.as_slice::<f32>()?[0] as f64 - expected).abs() <= 8e-7,
        "softmax lost small exponentials"
    );
    let values = (0..257).map(|i| 1f64 + (i % 5) as f64 * 1e-8).collect::<Vec<_>>();
    let input = Tensor::from_slice_on(&values, &[1, 257], device).await?;
    let w = Tensor::from_slice_on(&vec![1f64; 257], &[257], device).await?;
    let actual = rms_norm(&input, &w, 1e-9).await?.to_device(&Device::Cpu).await?;
    let denominator = (values.iter().map(|v| v * v).sum::<f64>() / 257. + 1e-9).sqrt();
    for (&x, &actual) in values.iter().zip(actual.as_slice::<f64>()?.iter()) {
        assert!((actual - x / denominator).abs() <= 5e-15, "F64 must not narrow to F32");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_rows_against_fp64() -> Result<()> {
    check(&Device::Cpu).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA reduction artifact"]
async fn cuda_rows_against_fp64() -> Result<()> {
    check(&clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP reduction artifact"]
async fn hip_rows_against_fp64() -> Result<()> {
    check(&Device::hip(0)?).await
}
