//! Independent scalar codec oracle; test device-resident conversion, not a CPU wrapper.
use clumsy_compute::{
    Cast,
    CastImpl,
    F8E4M3FN,
    encoding::ScaledF8E4M3FN,
};
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    F16,
    Fp8Scale,
    QuantizedFormat,
    QuantizedType,
    Tensor,
    TensorElement,
};

const SCALE: f32 = 2.;
fn reference(values: &[f32]) -> Vec<u8> {
    let mut bytes = vec![0; 16];
    bytes[..4].copy_from_slice(&SCALE.to_le_bytes());
    bytes.extend(
        values
            .iter()
            .map(|&x| F8E4M3FN::from_f32_saturating(x / SCALE).to_bits()),
    );
    bytes
}
fn decoded(bytes: &[u8]) -> Vec<f32> {
    bytes[16..]
        .iter()
        .map(|&code| F8E4M3FN::from_bits(code).to_f32() * SCALE)
        .collect()
}
async fn typed<X: TensorElement + CastImpl<f32> + std::fmt::Debug>(values: &[X], shape: &[usize], device: &Device) {
    let source = Tensor::from_slice_on(values, shape, device).await.unwrap();
    let expected = reference(&values.iter().map(|x| (*x).conv::<f32>()).collect::<Vec<_>>());
    let q = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&source, Fp8Scale::Value(SCALE))
        .await
        .unwrap();
    drop(source);
    assert_eq!(q.dtype(), X::DTYPE);
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&q).await.unwrap(), expected);
    assert!(q.device().same_device(&device.as_ref()));
    let real = decoded(&expected);
    assert_eq!(
        clumsy_tensor::quantized::dequantize::<f32>(&q)
            .await
            .unwrap()
            .to_device(&Device::Cpu)
            .await
            .unwrap()
            .as_slice::<f32>()
            .unwrap()
            .as_ref(),
        real
    );
    assert_eq!(
        clumsy_tensor::quantized::dequantize::<F16>(&q)
            .await
            .unwrap()
            .to_device(&Device::Cpu)
            .await
            .unwrap()
            .as_slice::<F16>()
            .unwrap()
            .as_ref(),
        real.iter().map(|x| F16::from_f32(*x)).collect::<Vec<_>>()
    );
    assert_eq!(
        clumsy_tensor::quantized::dequantize::<BF16>(&q)
            .await
            .unwrap()
            .to_device(&Device::Cpu)
            .await
            .unwrap()
            .as_slice::<BF16>()
            .unwrap()
            .as_ref(),
        real.iter().map(|x| BF16::from_f32(*x)).collect::<Vec<_>>()
    );
    // Indexed decode is distinct from the contiguous whole-block fast path.
    let transposed = clumsy_tensor::quantized::dequantize::<f32>(&q.permute(&[1, 0]).unwrap())
        .await
        .unwrap()
        .to_device(&Device::Cpu)
        .await
        .unwrap();
    let mut expected_transpose = Vec::new();
    for column in 0..shape[1] {
        for row in 0..shape[0] {
            expected_transpose.push(real[row * shape[1] + column]);
        }
    }
    assert_eq!(transposed.as_slice::<f32>().unwrap().as_ref(), expected_transpose);
    if real.len() >= 64 {
        let layout = clumsy_tensor::DynLayout::strided(&[3, 7], &[17, 2]).unwrap();
        let view = clumsy_tensor::quantized::dequantize::<f32>(&q.view(layout, 1).unwrap())
            .await
            .unwrap()
            .to_device(&Device::Cpu)
            .await
            .unwrap();
        let mut expected_view = Vec::new();
        for row in 0..3 {
            for column in 0..7 {
                expected_view.push(real[1 + row * 17 + column * 2]);
            }
        }
        assert_eq!(view.as_slice::<f32>().unwrap().as_ref(), expected_view);
    }
    let half = q.with_dequant_dtype(DType::F16).unwrap();
    let single = half.with_dequant_dtype(DType::F32).unwrap();
    assert!(q.shares_storage(&half) && half.shares_storage(&single));
    assert_eq!(q.dtype(), X::DTYPE);
    assert_eq!(
        half.quantized_type(),
        Some(QuantizedType {
            format: QuantizedFormat::ScaledF8E4M3FN,
            dequant_dtype: DType::F16
        })
    );
    assert_eq!(half.detach().dtype(), DType::F16);
    assert_eq!(half.to_device(&Device::Cpu).await.unwrap().dtype(), DType::F16);
    assert_eq!(half.permute(&[1, 0]).unwrap().dtype(), DType::F16);
    assert!(half.with_dequant_dtype(DType::U8).is_err());
    assert!(clumsy_tensor::quantized::dequantize::<u8>(&half).await.is_err());
}
async fn run(device: &Device) {
    for len in [0, 32, 96, 32768] {
        let values: Vec<_> = (0..len).map(|i| ((i * 17 % 257) as f32 - 128.) / 16.).collect();
        typed(&values, &[len / 32, 32], device).await;
        typed(
            &values.iter().map(|x| F16::from_f32(*x)).collect::<Vec<_>>(),
            &[len / 32, 32],
            device,
        )
        .await;
        typed(
            &values.iter().map(|x| BF16::from_f32(*x)).collect::<Vec<_>>(),
            &[len / 32, 32],
            device,
        )
        .await;
    }
    // Encode a strided source via the existing device-local dense copy.
    let values: Vec<_> = (0..96).map(|i| i as f32 / 32.).collect();
    let source = Tensor::from_slice_on(&values, &[32, 3], device)
        .await
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    let logical: Vec<_> = (0..3)
        .flat_map(|c| (0..32).map(move |r| (r * 3 + c) as f32 / 32.))
        .collect();
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(
            &clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&source, Fp8Scale::Value(SCALE))
                .await
                .unwrap()
        )
        .await
        .unwrap(),
        reference(&logical)
    );
    // Status propagation must not publish output or poison the execution owner.
    for value in [f32::INFINITY, f32::NAN] {
        assert!(
            clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(
                &Tensor::from_slice_on(&vec![value; 32 * 257], &[257, 32], device)
                    .await
                    .unwrap(),
                Fp8Scale::Value(SCALE)
            )
            .await
            .is_err()
        );
    }
    let valid = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(
        &Tensor::from_slice_on(&[f32::MAX; 32], &[1, 32], device).await.unwrap(),
        Fp8Scale::Value(SCALE),
    )
    .await
    .unwrap();
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&valid).await.unwrap(),
        reference(&[f32::MAX; 32])
    );
    #[cfg(feature = "ggml")]
    {
        // Narrow decode range and rounding are explicit, not silent clamping.
        let blocks = [
            clumsy_compute::encoding::Q8_0 {
                scale: F16::from_f32(1024.),
                codes: [127; 32],
            },
            clumsy_compute::encoding::Q8_0 {
                scale: F16::from_f32(257. / 256.),
                codes: [3; 32],
            },
        ];
        let q = clumsy_tensor::quantized::from_blocks(&blocks, device).await.unwrap();
        let half = clumsy_tensor::quantized::dequantize::<F16>(&q)
            .await
            .unwrap()
            .to_device(&Device::Cpu)
            .await
            .unwrap();
        assert!(half.as_slice::<F16>().unwrap()[0].to_f32().is_infinite());
        let single = clumsy_tensor::quantized::dequantize::<f32>(&q)
            .await
            .unwrap()
            .to_device(&Device::Cpu)
            .await
            .unwrap();
        assert_eq!(single.as_slice::<f32>().unwrap()[0], 130048.);
        let bf = clumsy_tensor::quantized::dequantize::<BF16>(&q)
            .await
            .unwrap()
            .to_device(&Device::Cpu)
            .await
            .unwrap();
        assert_eq!(bf.as_slice::<BF16>().unwrap()[32].to_f32(), 3.015625);
    }
    println!(
        "BLOCK_CODEC_PASS {device:?}: F32/F16/BF16 device encode/decode, exact oracle, views, status errors, no poisoned owner"
    );
}
#[clumsy_compute_macros::test]
async fn cpu_block_codecs() {
    run(&Device::Cpu).await;
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and current data/nn images"]
async fn cuda_block_codecs() {
    run(&Device::cuda(0).unwrap()).await;
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP and current data/nn images"]
async fn hip_block_codecs() {
    run(&Device::hip(0).unwrap()).await;
}
