use clumsy_compute::encoding::{
    Fp8Header,
    QuantizedBlock,
    ScaledF8E4M3FN,
    ScaledF8E5M2,
};
use clumsy_tensor::{
    DType,
    Device,
    F8E4M3FN,
    F8E5M2,
    Fp8Scale,
    Result,
    Tensor,
};

async fn run(device: &Device) -> Result<()> {
    assert_eq!(size_of::<Fp8Header>(), 16);
    assert_eq!(align_of::<Fp8Header>(), 16);
    macro_rules! check {
        ($fp8:ty,$block:ty) => {
            let format = <$block>::FORMAT;
            assert_eq!(format.header_bytes(), 16);
            assert_eq!(format.storage_alignment(), 16);
            let codes = (0..=255).map(<$fp8>::from_bits).collect::<Vec<_>>();
            let plain = Tensor::from_slice_on(&codes, &[16, 16], device).await?;
            assert!(!plain.is_quantized());
            let scaled = plain.with_fp8_scale(0.5).await?;
            assert_eq!(scaled.storage().num_bytes(), 272);
            assert!(scaled.storage().alignment() >= 16);
            assert_eq!(scaled.dtype(), DType::F32);
            assert!(!plain.shares_storage(&scaled));
            let bytes = scaled.encoded_bytes().await?;
            assert_eq!(&bytes[..4], &0.5f32.to_le_bytes());
            assert_eq!(&bytes[4..16], &[0; 12]);
            assert_eq!(&bytes[16..], &(0..=255).collect::<Vec<u8>>());
            let pool = clumsy_tensor::TensorPool::new(0);
            let pooled = pool
                .load_bytes(
                    &bytes,
                    clumsy_tensor::StorageFormat::Encoded(format),
                    &[16, 16],
                    device,
                    bytes.len(),
                )
                .await?;
            assert!(pooled.storage().alignment() >= 16);
            assert_eq!(pooled.encoded_bytes().await?, bytes);
            let transferred = scaled.to_device(&Device::Cpu).await?;
            assert!(transferred.storage().alignment() >= 16);
            assert_eq!(transferred.encoded_bytes().await?, bytes);
            let decoded = scaled.dequantize::<f32>().await?.to_device(&Device::Cpu).await?;
            for (i, got) in decoded.as_slice::<f32>()?.iter().enumerate() {
                let want = codes[i].to_f32() * 0.5;
                if want.is_nan() {
                    assert!(got.is_nan());
                } else {
                    assert_eq!(got.to_bits(), want.to_bits());
                }
            }
            // Copy only this strided, nonzero-origin view; retain exact source bits.
            let view = plain.narrow(0, 1, 3)?.narrow(1, 2, 5)?;
            let imported = view.with_fp8_scale(1.).await?;
            let want = (1..4)
                .flat_map(|row| (2..7).map(move |col| (row * 16 + col) as u8))
                .collect::<Vec<_>>();
            assert_eq!(&imported.encoded_bytes().await?[16..], want);
            assert_eq!(imported.storage().num_bytes(), 16 + 15);
            for scale in [0., -1., f32::NAN, f32::INFINITY] {
                assert!(plain.with_fp8_scale(scale).await.is_err());
            }
            let values = [-100000., -4., -1.125, -0., 0., 0.125, 0.375, 1.125, 4., 100000.];
            let source = Tensor::from_slice_on(&values, &[2, 5], device).await?;
            for scale in [0., -1., f32::NAN, f32::INFINITY] {
                assert!(
                    source
                        .quantize_with::<$block>(Fp8Scale::Value(scale))
                        .await
                        .is_err()
                );
            }
            let encoded = source.quantize_with::<$block>(Fp8Scale::Value(0.25)).await?;
            assert!(encoded.storage().alignment() >= 16);
            let bytes = encoded.encoded_bytes().await?;
            assert_eq!(&bytes[..4], &0.25f32.to_le_bytes());
            assert_eq!(&bytes[4..16], &[0; 12]);
            let want = values.map(|x| <$fp8>::from_f32_saturating(x / 0.25).to_bits());
            assert_eq!(&bytes[16..], want);
            let automatic = source.quantize_with::<$block>(Fp8Scale::AbsMax).await?;
            let bytes = automatic.encoded_bytes().await?;
            let scale = f32::from_le_bytes(bytes[..4].try_into()?);
            assert_eq!(scale, 100000. / <$fp8>::MAX.to_f32());
            assert_eq!(&bytes[4..16], &[0; 12]);
            assert_eq!(
                &bytes[16..],
                values.map(|x| <$fp8>::from_f32_saturating(x / scale).to_bits())
            );
            let zeros = Tensor::from_slice_on(&[0f32; 3], &[3], device).await?;
            let bytes = zeros
                .quantize_with::<$block>(Fp8Scale::AbsMax)
                .await?
                .encoded_bytes()
                .await?;
            assert_eq!(&bytes[..4], &1f32.to_le_bytes());
            assert_eq!(&bytes[16..], &[0; 3]);
            let empty = Tensor::from_slice_on::<f32>(&[], &[0], device).await?;
            let bytes = empty
                .quantize_with::<$block>(Fp8Scale::AbsMax)
                .await?
                .encoded_bytes()
                .await?;
            assert_eq!(bytes.len(), 16);
            assert_eq!(&bytes[..4], &1f32.to_le_bytes());
            assert_eq!(&bytes[4..], &[0; 12]);
            for peak in [f32::MIN_POSITIVE / 16., f32::from_bits(1)] {
                let tiny = Tensor::from_slice_on(&[peak], &[1], device).await?;
                let bytes = tiny
                    .quantize_with::<$block>(Fp8Scale::AbsMax)
                    .await?
                    .encoded_bytes()
                    .await?;
                let scale = (peak / <$fp8>::MAX.to_f32()).max(f32::from_bits(1));
                assert_eq!(&bytes[..4], &scale.to_le_bytes());
                assert_eq!(bytes[16], <$fp8>::from_f32_saturating(peak / scale).to_bits());
            }
            let bad = Tensor::from_slice_on(&[f32::NAN], &[1], device).await?;
            assert!(bad.quantize_with::<$block>(Fp8Scale::AbsMax).await.is_err());
            assert!(bad.quantize_with::<$block>(Fp8Scale::Value(1.)).await.is_err());
            for dtype in [DType::F32, DType::BF16] {
                let input = source
                    .to_dtype(dtype)
                    .await?
                    .narrow(1, 1, 3)?
                    .with_grad_dtype(DType::F32)?;
                let seed = Tensor::from_slice_on(&[1f32, -2., 3., -4., 5., -6.], &[2, 3], device).await?;
                for policy in [Fp8Scale::AbsMax, Fp8Scale::Value(0.25)] {
                    let encoded = input.quantize_with::<$block>(policy).await?;
                    assert!(encoded.requires_grad());
                    assert_eq!(encoded.gradient_spec().unwrap().dtype(), DType::F32);
                    let detached = input.detach().quantize_with::<$block>(policy).await?;
                    assert_eq!(
                        encoded.detach().encoded_bytes().await?,
                        detached.encoded_bytes().await?
                    );
                    let gradients = encoded.backward_with(&seed).await?;
                    let gradient = gradients.get(&input)?.unwrap().to_device(&Device::Cpu).await?;
                    assert_eq!(gradient.as_slice::<f32>()?, &[1., -2., 3., -4., 5., -6.]);
                    let untracked = clumsy_tensor::no_grad(input.quantize_with::<$block>(policy)).await?;
                    assert!(!untracked.requires_grad());
                }
            }
        };
    }
    check!(F8E4M3FN, ScaledF8E4M3FN);
    check!(F8E5M2, ScaledF8E5M2);
    println!(
        "SCALED_FP8_PASS {device:?}: aligned 16-byte header, all payload bits, strided import, fixed/absmax encoding"
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_scaled_fp8() -> Result<()> {
    run(&Device::Cpu).await
}
#[cfg(any(feature = "cuda", feature = "hip"))]
async fn replay(device: &Device) -> Result<()> {
    use clumsy_tensor::{
        NativeGraphCapture,
        TensorMut,
    };
    macro_rules! check {
        ($block:ty) => {
            for policy in [Fp8Scale::AbsMax, Fp8Scale::Value(0.25)] {
                let mut source = TensorMut::full(1f32, &[4], device).await?;
                drop(source.quantize_with::<$block>(policy).await?);
                let mut frame = NativeGraphCapture::record(device)?;
                drop(source.quantize_with::<$block>(policy).await?);
                unsafe {
                    frame.begin_capture()?;
                }
                let output = source.quantize_with::<$block>(policy).await;
                let graph = frame.finish();
                let output = output?;
                let mut graph = graph?;
                for values in [
                    [-64., 1., 0., 64.],
                    [0.; 4],
                    [f32::MIN_POSITIVE / 16.; 4],
                    [f32::from_bits(1); 4],
                    [f32::NAN, 1., 2., 3.],
                    [f32::INFINITY, 1., 2., 3.],
                    [-2., 0.25, 1., 2.],
                ] {
                    source.set_slice(&values).await?;
                    let result = unsafe { graph.launch() };
                    if values.iter().any(|x| !x.is_finite()) {
                        assert!(result.is_err(), "replay must reject nonfinite payload input");
                        continue;
                    }
                    result?;
                    let eager = source.quantize_with::<$block>(policy).await?;
                    assert_eq!(
                        output.encoded_bytes().await?,
                        eager.encoded_bytes().await?,
                        "replay {policy:?} {values:?}"
                    );
                }
            }
        };
    }
    check!(ScaledF8E4M3FN);
    check!(ScaledF8E5M2);
    println!("SCALED_FP8_REPLAY_PASS {device:?}: dynamic headers/payloads, invalid-input rejection, status reset");
    Ok(())
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA DATA/UNARY/REDUCE images"]
async fn cuda_scaled_fp8() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    let device = Device::cuda_with_images(0, images)?;
    run(&device).await?;
    replay(&device).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP DATA/UNARY/REDUCE images"]
async fn hip_scaled_fp8() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    let device = Device::hip_with_images(0, images)?;
    run(&device).await?;
    replay(&device).await
}
