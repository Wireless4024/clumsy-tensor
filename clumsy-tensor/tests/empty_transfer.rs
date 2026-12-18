//! Empty outputs need no device image; zero contraction with nonempty output does.
#![cfg(all(not(feature = "built-in"), any(feature = "cuda", feature = "hip")))]
use clumsy_tensor::F8E4M3FN;
use clumsy_tensor::{
    Device,
    F16,
    Result,
    Tensor,
    TensorError,
    transfer::set_auto_transfer,
};

async fn check(device: Device) -> Result<()> {
    let left = Tensor::from_slice_on::<f32>(&[], &[0, 2], &device).await?;
    let empty = Tensor::from_slice::<f32>(&[], &[0, 2])?;
    let dense = Tensor::from_slice(&[1f32; 6], &[2, 3])?;
    let activation = Tensor::from_slice_on::<f32>(&[], &[0, 32], &device).await?;
    let encoded = clumsy_tensor::quantized::with_fp8_scale(&Tensor::from_slice(&[F8E4M3FN::ONE; 96], &[3, 32])?, 1.)
        .await?
        .permute(&[1, 0])?;
    for result in [
        left.add(&empty.to_device(&device).await?).await,
        left.matmul(&dense.to_device(&device).await?, None).await,
        activation.matmul(&encoded.to_device(&device).await?, None).await,
    ] {
        assert_eq!(result?.numel(), 0);
    }
    set_auto_transfer(true);
    let results = [
        ("binary", left.add(&empty).await),
        ("dense matmul", left.matmul(&dense, None).await),
        ("encoded matmul", activation.matmul(&encoded, None).await),
    ];
    let mut failures = 0;
    for (name, result) in results {
        match result {
            Ok(output) => {
                assert_eq!(output.numel(), 0);
                assert!(output.device().same_device(&device.as_ref()));
                println!("Empty {name}: passed");
            }
            Err(error) => {
                failures += 1;
                println!("Empty {name}: {error:#}");
            }
        }
    }
    // Empty output must not bypass dtype, shape, or operation support checks.
    assert!(left.add(&Tensor::from_slice::<f64>(&[], &[0, 2])?).await.is_err());
    assert!(left.add(&Tensor::from_slice(&[1f32; 3], &[3])?).await.is_err());
    assert!(left.map_binary(&empty, &()).await.is_err());
    assert!(
        left.matmul(&Tensor::from_slice(&[1f32; 9], &[3, 3])?, None)
            .await
            .is_err()
    );
    let narrow = Tensor::from_slice_on::<F16>(&[], &[0, 2], &device).await?;
    assert!(
        narrow
            .matmul(&Tensor::from_slice::<F16>(&[], &[2, 0])?, None)
            .await
            .is_err()
    );
    let unsupported = Tensor::from_slice_on::<f64>(&[], &[0, 32], &device).await?;
    assert!(unsupported.matmul(&encoded, None).await.is_err());
    // Inputs have no elements, but all six output elements need initialization.
    let zero_left = Tensor::from_slice_on::<f32>(&[], &[2, 0], &device).await?;
    let zero_right = Tensor::from_slice::<f32>(&[], &[0, 3])?;
    let zero_encoded =
        clumsy_tensor::quantized::with_fp8_scale(&Tensor::from_slice::<F8E4M3FN>(&[], &[0, 3])?, 1.).await?;
    assert!(
        zero_left.matmul(&zero_right, None).await.is_err(),
        "nonempty dense output still needs an image"
    );
    assert!(
        zero_left.matmul(&zero_encoded, None).await.is_err(),
        "nonempty encoded matmul output still needs an image"
    );
    set_auto_transfer(false);
    assert_eq!(
        left.add(&empty).await.unwrap_err().downcast_ref::<TensorError>(),
        Some(&TensorError::BackendMismatch)
    );
    assert_eq!(
        failures, 0,
        "empty automatic operations must match explicit preparation"
    );
    device.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires CUDA/HIP without built-in images"]
async fn empty_outputs_preserve_validation_without_kernel_images() -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        println!("Checking CUDA without kernel images");
        check(Device::cuda_with_images(0, Vec::new())?).await?;
    }
    #[cfg(feature = "hip")]
    {
        println!("Checking HIP without kernel images");
        check(Device::hip_with_images(0, Vec::new())?).await?;
    }
    Ok(())
}
