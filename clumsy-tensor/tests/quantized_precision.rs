use clumsy_compute::{
    Cast,
    CastImpl,
};
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    F8E4M3FN,
    F16,
    Tensor,
    TensorElement,
};
#[path = "common/signed_fp8.rs"]
mod signed_fp8;

async fn run_type<X: TensorElement + CastImpl<f32> + std::fmt::Debug>(device: &Device)
where
    f32: CastImpl<X>,
{
    let (m, n, k) = (3, 5, 64);
    let (stored, weights) = signed_fp8::signed_weights(n * k, device).await.unwrap();
    let stored = stored.reshape(&[n, k]).unwrap();
    let input: Vec<X> = (0..2 * m * k)
        .map(|i| (((i % 13) as f32 - 6.) / 32.).conv::<X>())
        .collect();
    let x = Tensor::from_slice_on(&input, &[2, m, k], device).await.unwrap();
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let q = stored.with_dequant_dtype(dtype).unwrap();
        let rhs = q.permute(&[1, 0]).unwrap();
        assert!(stored.shares_storage(&rhs));
        assert_eq!(stored.dtype(), DType::F32);
        assert_eq!(rhs.dtype(), dtype);
        let result = x
            .matmul(&rhs, None)
            .await
            .unwrap()
            .to_device(&Device::Cpu)
            .await
            .unwrap();
        assert_eq!(result.dtype(), X::DTYPE);
        assert!(result.layout().dims().eq([2, m, n]));
        let got = result.as_slice::<X>().unwrap();
        for batch in 0..2 {
            for row in 0..m {
                for col in 0..n {
                    let mut expected = 0f32;
                    for inner in 0..k {
                        let value = weights[col * k + inner];
                        let value = match dtype {
                            DType::F32 => value,
                            DType::F16 => F16::from_f32(value).to_f32(),
                            DType::BF16 => BF16::from_f32(value).to_f32(),
                            _ => unreachable!(),
                        };
                        expected += input[(batch * m + row) * k + inner].conv::<f32>() * value;
                    }
                    let expected = expected.conv::<X>().conv::<f32>();
                    let got = got[(batch * m + row) * n + col].conv::<f32>();
                    assert!(
                        (got - expected).abs() <= 2e-5 * expected.abs().max(1.),
                        "activation {:?}, decode {dtype:?}: {got} vs {expected}",
                        X::DTYPE
                    );
                }
            }
        }
    }
}
async fn run(device: &Device) {
    run_type::<f32>(device).await;
    run_type::<F16>(device).await;
    run_type::<BF16>(device).await;
    // The high/reduced distinction changes reconstruction, not encoded payload.
    let q = clumsy_tensor::quantized::with_fp8_scale(
        &Tensor::from_slice_on(&[F8E4M3FN::ONE; 32], &[1, 32], device)
            .await
            .unwrap(),
        142.875,
    )
    .await
    .unwrap();
    let x = Tensor::from_slice_on(&[1f32; 32], &[1, 32], device).await.unwrap();
    let high = x
        .matmul(&q.permute(&[1, 0]).unwrap(), None)
        .await
        .unwrap()
        .to_device(&Device::Cpu)
        .await
        .unwrap();
    let reduced = x
        .matmul(
            &q.with_dequant_dtype(DType::BF16).unwrap().permute(&[1, 0]).unwrap(),
            None,
        )
        .await
        .unwrap()
        .to_device(&Device::Cpu)
        .await
        .unwrap();
    assert_eq!(high.as_slice::<f32>().unwrap()[0], 4572.);
    assert_eq!(reduced.as_slice::<f32>().unwrap()[0], 4576.);
    println!(
        "FP8_PRECISION_PASS {device:?}: 9 activation/decode combinations, F32 accumulation, logical transpose/batches, distinct reduced/high results"
    );
}
#[clumsy_compute_macros::test]
async fn cpu_quantized_precision() {
    run(&Device::Cpu).await;
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA images in CLUMSY_TEST_KERNEL_IMAGES"]
async fn cuda_quantized_precision() -> clumsy_tensor::Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    run(&Device::cuda_with_images(0, images)?).await;
    Ok(())
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP images in CLUMSY_TEST_KERNEL_IMAGES"]
async fn hip_quantized_precision() -> clumsy_tensor::Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    run(&Device::hip_with_images(0, images)?).await;
    Ok(())
}
